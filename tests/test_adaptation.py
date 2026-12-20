"""Offline contract tests using small synthetic networks, no hub or accelerator."""
import ast
from base64 import b64decode
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import pytest
from openaerialai.adaptation import Expert, Families, FAMILIES

ROOT = Path(__file__).resolve().parents[1]


def test_family_limits():
    db = Families()
    for family in FAMILIES:
        with pytest.raises(ValueError):
            db.select(family)
        for key in ("a", "b", "c"):
            db.register(family, Expert(key, str, str))
        assert db.inventory()[family] == ("a", "b", "c")
        with pytest.raises(ValueError):
            db.register(family, Expert("d", str, str))
        with pytest.raises(ValueError):
            db.select(family, ["a", "a"])


@pytest.mark.parametrize("name", ["01_prepare_cpu", "02_train_gpu"])
def test_notebooks(name):
    path = ROOT / f"notebooks/adapt_{name}.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
    env = {}
    exec(settings, env)
    with pytest.raises(PermissionError):
        exec(code, env)
    if name.startswith("02"):
        env.update(APPROVED_ACTION="dino", SOURCE_AND_WEIGHT_REVIEW=True, GPU="B200",
                   MINUTES=120, AVAILABLE_UNITS=500., APPROVED_UNITS=120., UNITS_PER_HOUR=50.)
        with pytest.raises(ValueError, match="105"):
            exec(code, env)
    fields = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(code).body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
              and n.targets[0].id in {"SOURCE_SHA", "PAYLOAD", "CHILD"}}
    compile(fields["CHILD"], "child", "exec")
    raw = b64decode(fields["PAYLOAD"])
    assert sha256(raw).hexdigest() == fields["SOURCE_SHA"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in (ROOT / "src/openaerialai").rglob("*.py"):
            assert z.read(f.relative_to(ROOT/"src").as_posix()) == f.read_text(encoding="utf-8").encode()


def test_plans_and_gpu():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from openaerialai.adaptation.train import gpu_matches, schedule, HASHES
    assert len(schedule("all", True)) == 12
    assert len(schedule("all", False)) == 9
    assert gpu_matches("G4", "NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert gpu_matches("T4", "Tesla T4")
    assert not gpu_matches("L4", "NVIDIA L40S")
    assert not gpu_matches("L4", "NVIDIA B200")
    summary = (ROOT / "results/landcover_2026-12-20_summary.json").read_text(encoding="utf-8")
    assert HASHES == json.loads(summary)["split_sha256"]


def test_conditional_calls():
    torch = pytest.importorskip("torch")
    db = Families()
    for name in ("dino", "mobile"):
        db.register("satellite_rgb", Expert(name, str, str))
    calls = []
    def predict(expert, batch):
        calls.append(len(batch))
        return batch if expert.name == "dino" else batch.flip(1)
    x = torch.tensor([[.95, .05], [.6, .4]])
    p, counts = db.cascade("satellite_rgb", "dino", "mobile", x, predict, .8)
    assert calls == [2, 1] and counts["mobile"] == 1 and p[1, 0] == .5


@pytest.mark.parametrize("kind", ["dino", "terra", "mobile"])
@pytest.mark.parametrize("method", ["frozen", "lora", "partial", "full"])
def test_backbone_updates(kind, method, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from torch import nn
    from openaerialai.adaptation import train
    from openaerialai.adaptation.models import Classifier
    from safetensors.torch import save_file, load_file
    from copy import deepcopy

    def layer():
        if kind == "mobile":
            return nn.Conv2d(8, 8, 1)
        block = nn.Sequential()
        block.add_module("q_proj" if kind == "dino" else "qkv", nn.Linear(8, 8))
        return block

    def features(enc, x):
        if kind == "mobile":
            return enc.blocks(x[:, :, None, None]).flatten(1)
        return enc.blocks(x)

    torch.manual_seed(42)
    encoder = nn.Module()
    encoder.blocks = nn.Sequential(*(layer() for _ in range(3)))
    initial = deepcopy(encoder)
    expert = Expert(kind, str, features)
    model = Classifier(expert, encoder, method, 10, width=8)
    assert (any(p.requires_grad for p in encoder.parameters())) == (method != "frozen")
    if method == "partial":
        assert all(not p.requires_grad for p in encoder.blocks[0].parameters())
    if method == "lora":
        assert all("parametrizations" in n for n, p in encoder.named_parameters() if p.requires_grad)
    x = torch.randn(20, 8)
    assert torch.equal(features(initial, x), features(encoder, x))
    data = {n: (x, torch.arange(20) % 10) for n in ("train", "validation", "calibration")}
    monkeypatch.setitem(train.EPOCHS, method, 2)
    state, info = train._fit(model, method, data, float("inf"), False)
    assert info["selected_epoch"] in (1, 2)
    assert torch.equal(features(initial, x), features(encoder, x)) == (method == "frozen")
    path = str(tmp_path/"trial.safetensors")
    save_file(state, path)
    new = Classifier(expert, initial, method, 10, width=8)
    new.restore(load_file(path))
    assert torch.equal(model(x), new(x))
