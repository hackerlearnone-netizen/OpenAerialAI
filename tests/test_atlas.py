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
import atlas
from arena.batching import backward_group
from atlas.drone import audit, views
from hl.checkpoint import Pause
from hl.data import load

END = float("inf")


def test_pair():
    hashes = set()
    for mode in ("prepare", "queue"):
        nb = json.loads((ROOT / f"notebooks/atlas_{mode}.ipynb").read_bytes())
        assert not any(c.get("outputs") for c in nb["cells"])
        code = "".join(nb["cells"][-1]["source"])
        compile(code, "notebook", "exec")
        args = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", None)
            in ("PAYLOAD", "SOURCE_SHA", "CHILD", "JOB")
        }
        raw = base64.b64decode(args["PAYLOAD"], validate=True)
        assert hashlib.sha256(raw).hexdigest() == args["SOURCE_SHA"]
        hashes.add(args["SOURCE_SHA"])
        assert "from atlas import run" in args["CHILD"]
        assert args["JOB"] == ("prepare" if mode == "prepare" else "atlas")
        assert "atlas-v1" in code
        compile(args["CHILD"], "runner", "exec")
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for p in (ROOT / "experiments/atlas").glob("*.py"):
                assert archive.read("atlas/" + p.name).decode() == p.read_text()
            assert all(f.endswith(".py") for f in archive.namelist())
    assert len(hashes) == 1


def test_tiles():
    def model(images):
        return [
            {
                "boxes": torch.tensor([[0.0, 0.0, 2.0, 2.0]]),
                "labels": torch.tensor([1]),
                "scores": torch.tensor([0.8]),
            }
        ]

    full, combined = views(model, torch.zeros(3, 10, 20))
    assert len(full["boxes"]) == 1 and len(combined["boxes"]) == 4
    assert [8, 4, 10, 6] in combined["boxes"].tolist()
    old = {
        "tp": [0, 2],
        "false_positives": 1,
        "per_class": {"car": 0.4},
        "mAP": 0.4,
        "AP50": 0.5,
    }
    new = {**old, "tp": [3, 1], "mAP": 0.5}
    assert audit(old, new)["review"]


def test_ignore():
    t = torch.tensor([[[1, 1, 255], [0, 0, 255]]])
    assert atlas.boundary(t).sum() == 4
    for name in ("land", "burn", "urban", "change"):
        z = torch.randn(1, 2, 2, 3, requires_grad=True)
        atlas.objective(name, t, 2)(z, t).backward()
        assert z.grad[:, :, :, 2].abs().sum() == 0


class CPU:
    report = None

    def select(self, *args):
        pass

    def predict(self, phase, net, x):
        with torch.no_grad():
            return net(x)

    def backward(self, *args):
        net, x, y, ids, loss, dense = args
        return backward_group(net, x, y, ids, 2, loss, dense, END)


@pytest.mark.parametrize("task", ["benv2", "urban", "change", "land", "burn"])
def test_resume(task, tmp_path):
    dense = task != "benv2"
    labels = ["background", "change"]
    model = torch.nn.Conv2d(3, 2, 1)
    if not dense:
        model = torch.nn.Sequential(
            model, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()
        )
    parent = tmp_path / "parent.safetensors"
    atlas.snapshot(model, parent)
    y = torch.randint(0, 2, (8, 8, 8)) if dense else torch.tensor([[1, 0], [0, 1]] * 4)
    data = {k: (torch.rand(8, 3, 8, 8), y) for k in atlas.PARTS}

    class Stop(CPU):
        def backward(self, *args):
            raise Pause()

    def run(auto):
        return atlas.continuation(
            model, data, labels, task, 137, tmp_path, auto, END, parent
        )

    with pytest.raises(Pause):
        run(Stop())
    assert (tmp_path / "resume.pt").exists()
    report = run(CPU())
    assert report["audit"]["count"] == 8
    assert report["half_detail"]["audit"]["count"] == 8
    assert len(list(tmp_path.glob("epoch-*.safetensors"))) == 3
    assert report == run(CPU())


def test_queue(tmp_path):
    calls = []

    def stage(name, dest):
        calls.append(name)
        if len(calls) == 2:
            raise Pause()
        sha = atlas.snapshot(torch.nn.Linear(1, 1), dest / "best.safetensors")
        return {"fit": {"sha": sha, "config": {"epochs": 0}}}

    with pytest.raises(Pause):
        atlas.execute(tmp_path, END, stage)
    atlas.execute(tmp_path, END, stage)
    assert calls.count("maps05") == 1
    assert load(tmp_path / "progress.json")["complete"]
    (tmp_path / "maps05/best.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        atlas.execute(tmp_path, END, stage)
    assert atlas.compatible(
        {"gpu": "NVIDIA L4", "torch": "2.9+cu128"},
        {"gpu": "NVIDIA A100-SXM4-40GB", "torch": "2.9+cu130"},
    )


def test_temporal_restore(tmp_path):
    from safetensors.torch import save_file
    from sensors3745.models import model

    p = atlas.checkpoint(tmp_path / "adaptation-v1", "change", 42)
    p.parent.mkdir(parents=True)
    net = model("42-siamese", 2).eval()
    save_file(net.state_dict(), str(p))
    new = atlas.architecture(tmp_path / "adaptation-v1", "change", [], 42, END)
    x = torch.rand(1, 6, 32, 32)
    assert torch.equal(net(x), new(x))


def test_detail_module():
    net = atlas.DetailModel(torch.nn.Conv2d(3, 2, 1), 2)
    x = torch.rand(2, 3, 16, 16)
    net(x).mean().backward()
    net.zero_grad(set_to_none=True)
    assert next(net.parameters()).grad is None
    assert atlas.detail(x, 1) is x
    assert not torch.equal(atlas.detail(x, 2), x)
