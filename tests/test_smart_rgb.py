import ast
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import smart_rgb as s
import torch
from rgb99 import save
from smart_rgb import restore as r
from torch import nn

from openaerialai.tracks.common import trainable

ROOT = Path(__file__).resolve().parents[1]


def test_split_reorders_and_rejects_mismatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data/eurosat"
    folder.mkdir(parents=True)
    path = folder / "test.txt"
    path.write_text("A_1.jpg\nB_2.jpg\n")
    monkeypatch.setitem(s.PUBLIC, "eurosat", (None, None, ["", "", s.digest(path)]))
    ds = SimpleNamespace(
        samples=[("B_2.tif", 1), ("A_1.tif", 0)], split_filenames={"test": "test.txt"}
    )
    args = ds, "test", torch.arange(2), ["A", "B"]
    assert s.audit_split(*args)[1] == [1, 0]
    ds.samples[0] = ("A_1.tif", 0)
    with pytest.raises(ValueError):
        s.audit_split(*args)


def test_policies():
    p = torch.tensor([[0.9, 0.1], [0.51, 0.49]])
    pred = {k: p.clone() for k in s.KEYS}
    pred[s.KEYS[1]][1] = torch.tensor([0.01, 0.99])
    policies = {"smart02": {"order": list(s.KEYS), "thresholds": [0.7, 0.5]}}
    scores = s.policy_scores(pred, torch.arange(2), ["a", "b"], policies)
    assert scores["smart02"]["accuracy"] == 1
    assert scores["smart02"]["simulated_calls"] == [2, 1, 0]
    assert scores[s.KEYS[0]]["accuracy"] == 0.5


def test_restores_and_freezes(tmp_path, monkeypatch):
    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 16)

        def forward(self, x):
            return self.fc1(x)

    base = Expert()

    def create(*args):
        net = Expert()
        net.load_state_dict(base.state_dict())
        return net, 16

    monkeypatch.setattr(r, "encoder", create)
    net, _ = create()
    r.tune(net, "lora")
    original = nn.Sequential(net, nn.Linear(16, 10)).eval()
    path = tmp_path / "weights.safetensors"
    checksum = save(path, trainable(original))
    frozen = r.restore_expert(tmp_path, path, "large-lora", checksum)
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    x = torch.randn(8, 16)
    torch.testing.assert_close(frozen(x), original(x))
    with pytest.raises(ValueError):
        r.restore_expert(tmp_path, path, "large-lora", "wrong")


def test_both_heads_and_integrity(tmp_path):
    y = torch.arange(10)
    path = tmp_path / "weights.safetensors"
    save(path, {"1.weight": torch.eye(10), "1.bias": torch.zeros(10)})
    for name, state in [
        ("test", {"x": torch.eye(10), "y": y}),
        (
            "refit",
            {"weight": torch.eye(10).flip(0), "bias": torch.zeros(10), "classes": y},
        ),
    ]:
        s.write(
            tmp_path / (name + ".json"),
            {"sha": save(tmp_path / (name + ".safetensors"), state)},
        )
    old, new = s.predictions(tmp_path, path, y)
    assert torch.equal(old.argmax(1), y)
    assert torch.equal(new.argmax(1), y.flip(0))
    with pytest.raises(ValueError):
        s.predictions(tmp_path, path, y.flip(0))


def test_snapshots():
    hashes = set()
    for stage in ("prepare", "queue"):
        nb = json.loads((ROOT / f"notebooks/smart_rgb_{stage}.ipynb").read_bytes())
        assert not any(c.get("outputs") for c in nb["cells"])
        code = "".join(nb["cells"][-1]["source"])
        compile(code, stage, "exec")
        assert '"-m", "smart_rgb"' in code and "check_rgb_inputs" not in code
        (payload,) = [
            n.value
            for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and n.value.startswith("UEsDB")
        ]
        raw = base64.b64decode(payload)
        sha = hashlib.sha256(raw).hexdigest()
        hashes.add(sha)
        assert sha in code
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert all(name.endswith(".py") for name in z.namelist())
            for name in ("__init__", "__main__", "model", "restore"):
                key = "smart_rgb/" + name + ".py"
                assert z.read(key).decode() == (ROOT / "experiments" / key).read_text(
                    encoding="utf8"
                )
    assert len(hashes) == 1
