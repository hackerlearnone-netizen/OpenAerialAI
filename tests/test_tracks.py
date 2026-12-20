"""Offline checks. No remote checkpoints, datasets, Colab runtime or GPU."""

import ast
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("job", ["prepare", "A", "B", "C_pilot", "C_large"])
def test_separate_runtime_and_snapshot(job):
    path = ROOT / "notebooks" / f"track_{job}.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
    env = {}
    exec(settings, env)
    with pytest.raises(PermissionError):
        exec(code, env)
    assert env["JOB"] == job
    assert env["GPU"] == {"prepare": "CPU", "C_large": "B200"}.get(job, "L4")
    if job == "prepare":
        assert env["SCOPE"] == "AB"
    if job == "C_large":
        assert "pilot.json" in code
        env.update(APPROVED_ACTION=job, SOURCE_AND_WEIGHT_REVIEW=True, MINUTES=106)
        with pytest.raises(ValueError, match="105"):
            exec(code, env)
    fields = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("PAYLOAD", "SOURCE_SHA", "CHILD")
    }
    compile(fields["CHILD"], "child", "exec")
    raw = b64decode(fields["PAYLOAD"])
    assert sha256(raw).hexdigest() == fields["SOURCE_SHA"]
    with ZipFile(BytesIO(raw)) as z:
        for f in (ROOT / "src/openaerialai").rglob("*.py"):
            assert (
                z.read(f.relative_to(ROOT / "src").as_posix()) == f.read_text(encoding="utf-8").encode()
            )


@pytest.fixture
def torch():
    pytest.importorskip("safetensors")
    return pytest.importorskip("torch")


def test_three_step_conditional_indices(torch):
    from openaerialai.tracks.rgb import cascade

    calls = []
    p = torch.tensor([[0.96, 0.04], [0.50, 0.50], [0.60, 0.40], [0.90, 0.10]])

    def predict(k, ids):
        calls.append((k, ids.tolist()))
        if k == "a":
            return p[ids]
        return torch.tensor([[0.95, 0.05], [0.40, 0.60]]) if k == "b" else torch.tensor([[0.20, 0.80]])

    out, count = cascade(("a", "b", "c"), (0.8, 0.7), torch.arange(4), predict)
    assert calls == [("a", [0, 1, 2, 3]), ("b", [1, 2]), ("c", [2])]
    assert count == {"a": 4, "b": 2, "c": 1}
    assert torch.allclose(out[2], torch.tensor([0.4, 0.6]))
    assert torch.equal(out[0], p[0])


def test_rank_and_restore(torch):
    from openaerialai.tracks.rgb import ranked
    from openaerialai.adaptation import Expert
    from openaerialai.tracks.common import restore, trainable

    for rank in (4, 8, 16, 32):
        enc = torch.nn.Module()
        enc.q_proj = torch.nn.Linear(384, 384)
        expert = Expert("dino", str, lambda e, x: e.q_proj(x))
        model = ranked(expert, enc, rank, 42)
        assert sum(p.numel() for p in enc.parameters() if p.requires_grad) == 768 * rank
        restore(model, trainable(model))


def test_spectral_pairing(torch, tmp_path):
    from openaerialai.tracks.prepare import _save, read
    from openaerialai.tracks.spectral import HLS, S2, spectral_data

    assert HLS == (1, 2, 3, 12, 10, 11) and sorted(S2) == list(range(13))
    x = torch.arange(13).short().view(1, 13, 1, 1)
    y = torch.tensor([1])
    info = {"ms": {"train": _save(tmp_path, "ms_train", x, y)}}
    rgb = {"train": (torch.zeros(1, 3, 1, 1).byte(), y)}
    assert spectral_data(tmp_path, info, rgb, True)["train"][0].shape == (1, 16, 1, 1)
    with pytest.raises(ValueError, match="labels"):
        spectral_data(tmp_path, info, {"train": (rgb["train"][0], y + 1)})
    with pytest.raises(ValueError, match="mismatch"):
        read(tmp_path, "ms_train", "bad")


def test_control_and_restart(torch, tmp_path):
    from openaerialai.tracks.spectral import SpectralCNN, Probe
    from openaerialai.tracks.common import fit, evaluate

    x, y = torch.randint(0, 3000, (10, 13, 32, 32), dtype=torch.int16), torch.arange(10)
    data = {n: (x, y) for n in ("train", "calibration", "validation", "fresh")}
    for visible in (True, False):
        model = Probe(SpectralCNN(x, visible))
        tag = str(visible)
        meta = fit(model, data, tmp_path, tag, float("inf"), 1, 0.001)
        p = evaluate(model, data, meta["temperature"], float("inf"))["fresh"]
        assert p.shape == (10, 10)
        new = Probe(SpectralCNN(x, visible))
        assert fit(new, data, tmp_path, tag, float("inf"), 1, 0.001) == meta
        assert torch.equal(p, evaluate(new, data, meta["temperature"], float("inf"))["fresh"])
        with pytest.raises(ValueError, match="Incompatible"):
            fit(new, data, tmp_path, tag, float("inf"), 2, 0.001)


def test_large_requires_identical_pilot(torch, monkeypatch, tmp_path):
    from openaerialai.tracks import fusion

    monkeypatch.setattr(fusion, "prepare_job", lambda *a: (tmp_path, {}, None, tmp_path))
    for stale in (False, True):
        if stale:
            (tmp_path / "pilot.json").write_text('{"identity":{}}')
        with pytest.raises(PermissionError, match="pilot"):
            fusion.run_c(tmp_path, tmp_path, "demo", float("inf"), False)


def test_mini_fusion(torch):
    from openaerialai.tracks.fusion import Fusion, _step
    from openaerialai.adaptation import Expert

    model = Fusion.__new__(Fusion)
    torch.nn.Module.__init__(model)
    model.expert = Expert("dino", str, lambda e, x: e(x.float().mean((2, 3))))
    model.rgb = torch.nn.Linear(3, 4)
    model.ms = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(13, 5))
    model.head = torch.nn.ModuleList([torch.nn.Linear(n, 10) for n in (4, 5, 9)])
    loss = _step(model, torch.optim.AdamW(model.parameters()), torch.randn(4, 16, 1, 1), torch.arange(4))
    assert torch.isfinite(loss)
    assert model.rgb.weight.grad.abs().sum() > 0 and model.ms[1].weight.grad.abs().sum() > 0
