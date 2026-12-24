import ast
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import fsp
from arena.batching import backward_group
from hl.checkpoint import Pause
from hl.data import load

END = float("inf")


def test_spatial_stages_have_distinct_caches(tmp_path, monkeypatch):
    paths = []

    def dataset(root, local, manifest, task, end):
        path = local / task
        path.mkdir(parents=True, exist_ok=False)
        paths.append(path)
        raise Pause()

    monkeypatch.setattr(fsp, "dataset", dataset)
    monkeypatch.setattr(fsp, "AutoBatch", lambda *args: None)
    monkeypatch.setattr(fsp, "checkpoint", lambda *args: tmp_path)
    monkeypatch.setattr(fsp, "digest", lambda path: "verified")
    ready = {
        "labels": [], "source": fsp.ORIGINAL_FSP_SOURCE, "inputs": {},
        "parents": {str(s): "verified" for s in fsp.SEEDS},
    }
    for name in fsp.PLAN:
        if name.startswith("spatial-"):
            with pytest.raises(Pause):
                fsp.stage(name, tmp_path, tmp_path, tmp_path, tmp_path, ready, END)
    assert len(set(paths)) == 4


def test_bundle():
    hashes = set()
    for name in ("prepare", "queue"):
        nb = json.loads((ROOT / f"notebooks/fsp_{name}.ipynb").read_bytes())
        assert not any(c.get("outputs") for c in nb["cells"])
        code = "".join(nb["cells"][-1]["source"])
        args = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "")
            in ("JOB", "SOURCE_SHA", "CHILD", "PAYLOAD")
        }
        raw = base64.b64decode(args["PAYLOAD"], validate=True)
        assert hashlib.sha256(raw).hexdigest() == args["SOURCE_SHA"]
        hashes.add(args["SOURCE_SHA"])
        assert "from fsp import run" in args["CHILD"]
        assert "fsp-v1" in code
        assert ("files.upload()" in code) == (name == "prepare")
        assert args["JOB"] == ("prepare" if name == "prepare" else "fsp")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert all(k.endswith(".py") for k in z.namelist())
            for p in (ROOT / "experiments/fsp").glob("*.py"):
                assert z.read("fsp/" + p.name).decode() == p.read_text()
    assert len(hashes) == 1


def test_modalities():
    x = torch.ones(2, 6, 16, 16)
    assert fsp.transform(x, "no_sar").sum() == 2 * 4 * 256
    assert fsp.transform(x, "no_optical").sum() == 2 * 2 * 256
    assert fsp.transform(x, "obscured").sum() == x.sum() - 2 * 4 * 64
    assert x.min() == 1
    for mode in ("gated", "optical", "sar"):
        assert fsp.Paired(mode)(x).shape == (2, 2, 16, 16)


def test_stats():
    x = torch.arange(128 * 13 * 4).view(128, 13, 2, 2)
    v = fsp.statistics(x)
    assert torch.allclose(
        torch.tensor(v["mean"]), x[:, fsp.HLS].float().mean((0, 2, 3))
    )
    with pytest.raises(ValueError):
        fsp.statistics(torch.ones_like(x))
    a = {"metrics": {"recall": {"a": 0.6}}, "quality": [1, 0, 0]}
    b = {"metrics": {"recall": {"a": 0.9}}, "quality": [0, 1, 1]}
    assert fsp.compare(a, b)["worse"] == 1
    assert fsp.compare(a, b)["review"]


class Auto:
    report = None

    def select(self, *args):
        pass

    def predict(self, phase, net, x):
        return net(x)

    def backward(self, *args):
        net, x, y, ids, loss, dense = args
        return backward_group(net, x, y, ids, 2, loss, dense, END)


@pytest.mark.parametrize("mode", ["gated", "native", "normalized"])
def test_resume(mode, tmp_path):
    fusion = mode == "gated"
    x = torch.rand(8, 6, 16, 16)
    y = torch.randint(0, 2, (8, 16, 16)) if fusion else torch.arange(8) % 2
    data = {k: (x, y) for k in fsp.PARTS}
    model = torch.nn.Conv2d(6, 2, 1)
    if not fusion:
        model = torch.nn.Sequential(
            model, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()
        )

    def fit(auto):
        return fsp.fit(model, data, ["a", "b"], auto, tmp_path, END, 42, mode)

    class Stop(Auto):
        def backward(self, *args):
            raise Pause()

    with pytest.raises(Pause):
        fit(Stop())
    assert (tmp_path / "resume.pt").exists()
    result = fit(Auto())
    assert not (tmp_path / "resume.pt").exists()
    assert len(list(tmp_path.glob("epoch-*.safetensors"))) == result["config"]["epochs"]
    assert result == fit(Auto())


def test_queue(tmp_path):
    calls = []

    def stage(name, folder):
        calls.append(name)
        if len(calls) == 2:
            raise Pause()
        sha = fsp.snapshot(torch.nn.Linear(1, 1), folder / "best.safetensors")
        return {"fit": {"sha": sha, "config": {"epochs": 0}}}

    with pytest.raises(Pause):
        fsp.execute(tmp_path, END, stage)
    fsp.execute(tmp_path, END, stage)
    assert calls.count("fusion") == 1 and load(tmp_path / "progress.json")["complete"]
    (tmp_path / "fusion/best.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        fsp.execute(tmp_path, END, stage)


def test_unlabeled_scene():
    d = torch.zeros(2, 6, 16, 16)
    t = torch.ones(2, 16, 16, dtype=torch.long)
    t[0] = 255
    result = fsp.evaluate(fsp.Paired("gated"), (d, t), [], True, None, END, "paired")
    assert result["quality"][0] is None
    assert fsp.compare(result, result)["unsupported"] == 1


def test_private_zip_rejected(tmp_path):
    with zipfile.ZipFile(tmp_path / "fusion-private.zip", "w") as z:
        z.writestr("gated.safetensors", b"bad")
    with pytest.raises(ValueError, match="Bad private"):
        fsp.unpack(tmp_path)
