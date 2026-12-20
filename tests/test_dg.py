"""Offline checks for D through G, real training loops with tiny synthetic encoders."""

import ast
import json
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


@pytest.mark.parametrize("train,name", [(False, "prepare"), (True, "queue")])
def test_notebook(train, name):
    from build_dg import build

    nb = json.loads((ROOT / "notebooks" / f"dg_{name}.ipynb").read_text())
    assert nb == build(train)
    a, b = ["".join(cell["source"]) for cell in nb["cells"][1:]]
    env = {}
    exec(a, env)
    with pytest.raises(PermissionError):
        exec(b, env)
    assert env["GPU"] == ("L4" if train else "CPU")
    child = next(
        ast.literal_eval(n.value)
        for n in ast.parse(b).body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "CHILD"
    )
    assert "from dg import run" in child
    compile(child, "child", "exec")


@pytest.mark.parametrize("use_uv", [True, False])
def test_bootstrap_without_ensurepip(monkeypatch, tmp_path, use_uv):
    import shutil
    import textwrap
    from build_dg import BOOTSTRAP

    calls = []
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/uv" if use_uv else None)
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    venv = tmp_path / "venv"
    python = str(venv / "bin/python")
    exec(textwrap.dedent(BOOTSTRAP), dict(sys=sys, Path=Path, venv=venv, python=python, run=calls.append))
    create, probe = calls
    assert "--system-site-packages" in create and create[-1] == str(venv)
    if use_uv:
        assert create[:4] == ["/bin/uv", "venv", "--python", sys.executable]
        assert "--seed" in create
    else:
        assert create[:3] == [sys.executable, "-m", "venv"]
        assert "--without-pip" in create
    assert probe[:2] == [python, "-c"] and "pip" in probe[2]


@pytest.fixture
def dgmod():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import dg

    torch.set_num_threads(1)
    return dg


def test_restart_and_guard(dgmod, tmp_path):
    dg = dgmod
    seen = []

    def run(job, folder):
        if job == "F-ms" and len(seen) == 3 and not (folder / "retry").exists():
            (folder / "retry").touch()
            raise TimeoutError
        seen.append(job)
        (folder / "summary.json").write_text(json.dumps(dict(selected="r8", accuracy={}, groups={})))

    with pytest.raises(TimeoutError):
        dg.queue(tmp_path, {}, float("inf"), run)
    assert not (tmp_path / "summary.json").exists()
    dg.queue(tmp_path, {}, float("inf"), run)
    assert tuple(seen) == dg.TASKS
    with pytest.raises(ValueError):
        dg.queue(tmp_path, {"new": 1}, float("inf"), run)


def test_resisc_reader(dgmod, tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    from dg import data
    from PIL import Image
    from pyarrow import parquet

    b = BytesIO()
    Image.new("RGB", (256, 256)).save(b, format="JPEG")
    rows = [dict(image_id=str(i), label=i, image={"bytes": b.getvalue()}) for i in range(45)]
    path = tmp_path / "test.parquet"
    parquet.write_table(pa.Table.from_pylist(rows), path)
    seen = set()
    x, y = data.decode(path, 45, seen, float("inf"))
    assert x.shape == (45, 3, 224, 224) and y.tolist() == list(range(45))
    with pytest.raises(ValueError):
        data.decode(path, 45, seen, float("inf"))


def test_spatial_and_public(dgmod, tmp_path, monkeypatch):
    import torch
    from dg import public as p
    from dg import spatial as s
    from torch import nn

    from openaerialai.tracks.spectral import Probe, inject

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(4, 4)

        def forward(self, x):
            return self.qkv(x)

    class Features(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential()
            self.encoder.add_module("encoder", nn.Sequential(Block(), Block(), Block()))
            self.encoder.requires_grad_(False)
            inject(self)

        def forward(self, x):
            return self.encoder(x)

    monkeypatch.setattr(s, "load_model", lambda *args: Probe(Features(), 4))
    monkeypatch.setattr(s, "DEVICE", "cpu")
    monkeypatch.setattr(p, "DEVICE", "cpu")
    monkeypatch.setattr(s, "SEEDS", (1, 2))
    monkeypatch.setattr(p, "SEEDS", (1, 2))
    assert len(s.PLANS) == 7
    assert (
        s.base(tmp_path, 16, 1).features.encoder.encoder[0].qkv.parametrizations.weight[0].a.shape[0]
        == 16
    )
    monkeypatch.setattr(s, "PLANS", {k: s.PLANS[k] for k in ("r8", "partial")})
    data = {
        k: (torch.randn(10, 4), torch.arange(10))
        for k in ("train", "validation", "calibration", "policy", "test", "fresh")
    }
    summary = s.optimize(tmp_path, tmp_path / "D", data, float("inf"))
    assert summary["selected"] in s.PLANS

    class FakeRGB(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 4)
            self.expert = SimpleNamespace(feature_fn=lambda m, x: m(x))
            self.head = nn.Linear(4, 10)

        def forward(self, x):
            return self.head(self.encoder(x))

    monkeypatch.setattr(
        s,
        "registry",
        lambda: SimpleNamespace(select=lambda *a: [SimpleNamespace(loader=lambda *a: None)]),
    )
    monkeypatch.setattr(s, "ranked", lambda *a: FakeRGB())
    result = s.fuse(tmp_path, tmp_path / "E", data, data, float("inf"), summary["selected"])
    assert len(result["accuracy"]) == 7
    assert "vs_terra_base" in result["runs"][0]["methods"]["mlp"]["test"]
    assert len(p.experts("resisc45")) == 4
    monkeypatch.setattr(p, "read", lambda bank, name, sha: data[name[3:]])
    monkeypatch.setattr(p, "resident", lambda d: d)
    info = dict(labels=list(range(10)), files={k: k for k in data})
    for i in range(2):
        r = p.benchmark(tmp_path, tmp_path, tmp_path / "F", float("inf"), "ms", info)
        assert len(r["groups"]["terra-base-lora8"]["runs"]) == 2
