"""Offline synthetic checks for independent L4 tracks. No external data or GPUs."""

import ast
import json
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("job", ["prepare", "stability", "fusion", "screen", "benchmark"])
def test_launchers(job):
    nb = json.loads((ROOT / "notebooks" / f"study_{job}.ipynb").read_text())
    settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
    env = {}
    exec(settings, env)
    with pytest.raises(PermissionError):
        exec(code, env)
    assert env["GPU"] == ("CPU" if job == "prepare" else "L4")
    assert env["JOB"] == job and "B200" not in settings
    fields = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(code).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in ("CHILD", "PAYLOAD", "SOURCE_SHA")
    }
    compile(fields["CHILD"], "child", "exec")
    raw = b64decode(fields["PAYLOAD"])
    assert sha256(raw).hexdigest() == fields["SOURCE_SHA"]
    with ZipFile(BytesIO(raw)) as z:
        for f in (ROOT / "src").rglob("*.py"):
            assert f.read_text(encoding="utf-8").encode() == z.read(
                f.relative_to(ROOT / "src").as_posix()
            )


@pytest.fixture
def torch():
    pytest.importorskip("safetensors")
    return pytest.importorskip("torch")


def test_external_family_and_masks(torch):
    from openaerialai_studies.public import (
        aerial_family,
        aerial_features,
        classification,
        validate,
    )

    assert aerial_family().inventory()["aerial_rgb"] == ("dino", "mobile", "terra")
    with pytest.raises(ValueError):
        aerial_features("mobile", None, torch.ones(1, 3, 64, 64))
    assert aerial_features("mobile", lambda x: x.mean((2, 3)), torch.ones(1, 3, 224, 224)).shape == (
        1,
        3,
    )
    groups = {"train": ["1"], "validation": ["2"], "test": ["3"]}
    assert len(validate(groups, [1, 1, 1])) == 3
    with pytest.raises(ValueError):
        validate(dict(groups, test=["1"]), [1, 1, 1])
    row = classification(torch.eye(21), torch.arange(21), list(range(21)))
    assert row["accuracy"] == 1 and row["macro_f1"] == 1 and len(row["confusion"]) == 21


def test_fit_and_resume(torch, tmp_path):
    from openaerialai_studies.engine import fit, scores, statistics

    model = torch.nn.Sequential()
    model.add_module("head", torch.nn.Linear(4, 10))
    data = {
        n: (torch.randn(10, 4), torch.arange(10))
        for n in ("train", "validation", "test", "fresh", "calibration", "policy")
    }
    info = fit(model, data, tmp_path, float("inf"), seed=42, lr=0.01, epochs=2)
    assert info == fit(model, data, tmp_path, float("inf"), seed=42, lr=0.01, epochs=2)
    with pytest.raises(ValueError):
        fit(model, data, tmp_path, float("inf"), seed=43, lr=0.01, epochs=2)
    assert set(scores(model, data, 1.0, float("inf"))) == {"policy", "test", "fresh"}
    assert statistics([{"test": {"accuracy": x}} for x in (0.0, 0.5, 1.0)])["test"]["sd"] == 0.5


def test_fusion_sweep_with_synthetic_branches(torch, monkeypatch, tmp_path):
    from torch import nn

    from openaerialai.adaptation.models import LowRank
    from openaerialai_studies import compare as c

    class Feature(nn.Module):
        def __init__(self, n, d):
            super().__init__()
            self.qkv = nn.Linear(n, d)
            nn.utils.parametrize.register_parametrization(self.qkv, "weight", LowRank(self.qkv.weight))

        def forward(self, x):
            return self.qkv(x.float())

    class D(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Feature(3, 384)
            self.expert = SimpleNamespace(feature_fn=lambda e, x: e(x))
            self.head = nn.Linear(384, 10)

        def forward(self, x):
            return self.head(self.encoder(x))

    monkeypatch.setattr(c, "DEVICE", "cpu")
    monkeypatch.setattr(c, "find_runs", lambda *a: ("a", "b"))
    monkeypatch.setattr(c, "checkpoint", lambda *a: dict(sha256="test", temperature=1.0))
    monkeypatch.setattr(
        c,
        "registry",
        lambda: SimpleNamespace(select=lambda *a: [SimpleNamespace(loader=lambda *a: None)]),
    )
    monkeypatch.setattr(c, "base_report", lambda *a: {})
    monkeypatch.setattr(c, "ranked", lambda *a: D())
    monkeypatch.setattr(c, "terra", lambda *a: None)
    monkeypatch.setattr(c, "inject", lambda *a: None)
    monkeypatch.setattr(c, "Native", lambda *a: Feature(13, 192))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    labels = torch.arange(10)
    rgb = {
        n: (torch.randint(0, 5, (10, 3)), labels)
        for n in ("train", "validation", "test", "fresh", "policy", "calibration")
    }
    ms = {n: (torch.randint(0, 10, (10, 13)), labels) for n in rgb}
    c.fusion(tmp_path, tmp_path, tmp_path, rgb, ms, float("inf"), "a", "b")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert len(summary["seeds"]) == 3
    assert set(summary["accuracy"]) == {
        "rgb",
        "spectral",
        "conditional",
        "pair",
        "weighted",
        "mlp",
        "features",
        "joint_lora",
    }
    calls = []
    a = torch.tensor([[0.9, 0.1], [0.45, 0.55]])

    def extra(x):
        calls.append(len(x))
        return torch.tensor([[0.8, 0.2]])

    p, n = c.conditional(a, a, extra, 0.8, 0.5)
    assert n == 1 and calls == [1] and p[1, 0] > 0.6


def test_large_weight_hashes(torch):
    from openaerialai_studies.large import FILES

    assert len(FILES) == 2 and all(len(v[1]) == 64 for v in FILES.values())
