import ast
import base64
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
import renew711 as r
from renew711 import policy as p
from renew711 import run
from safetensors.torch import save_file


@pytest.mark.parametrize("name", list(r.TASKS))
def test_init(tmp_path, name):
    base, _, classes = r.TASKS[name]
    parent = r.detector(base)
    file = tmp_path / "parent.safetensors"
    save_file(parent.state_dict(), str(file))
    model = r.architecture(name, file)
    head = model.head.classification_head
    assert head.num_classes == classes
    if classes != 4:
        assert torch.equal(
            head.cls_logits.weight[-1],
            parent.head.classification_head.cls_logits.weight[0],
        )
    model.transform.min_size = (128,)
    model.transform.max_size = 128
    losses = model(
        [torch.rand(3, 128, 128), torch.rand(3, 64, 64)],
        [
            {
                "boxes": torch.tensor([[1.0, 2, 24, 19]]),
                "labels": torch.tensor([classes - 1]),
            }
        ]
        * 2,
    )
    assert torch.isfinite(sum(losses.values()))
    sum(losses.values()).backward()


def test_focus():
    target = {
        "labels": torch.tensor([3, 1]),
        "boxes": torch.tensor([[948.0, 530, 960, 544], [10.0, 20, 30, 40]]),
    }
    im, t = r.focus(torch.rand(3, 544, 960), target, 3)
    assert im.shape == (3, 272, 480)
    assert t["labels"].tolist() == [3]
    assert torch.all(t["boxes"][:, 2:] > t["boxes"][:, :2])
    rows = [{"boxes": [[1, 1, 2, 3, 4], [2, 3, 4, 5, 6]]}]
    assert r.cars(rows, "songdo")[0]["boxes"] == [[1, 1, 2, 3, 4]]
    assert r.cars(rows, "parking")[0]["boxes"] == [[1, 3, 4, 5, 6]]


def test_choice():
    ref = {
        "detector": "pyramid",
        "weight": 0.45,
        "threshold": 0.5,
        "min_hits": 1,
        "FP": 90,
        "recall": 0.4,
        "IDF1": 0.25,
        "MOTA": -0.3,
    }
    bad = {**ref, "min_hits": 4, "FP": 1, "recall": 0.2, "MOTA": 0.5}
    improved = {**ref, "threshold": 0.6, "FP": 80, "recall": 0.38, "MOTA": -0.2}
    assert p.choose([ref, bad, improved]) == improved
    assert p.choose([ref, bad]) == ref
    assert len(p.filter_tracks([{"track": i} for i in [0, 0, 1]], 2)) == 2


def test_routes(tmp_path, monkeypatch):
    weights = {}
    for k in p.MODES:
        weights[k] = tmp_path / (k + ".safetensors")
        save_file(p.renew2.model(k).state_dict(), str(weights[k]))
    monkeypatch.setattr(
        p.renew2,
        "read",
        lambda *args: (
            torch.ones(2, 4, 16, 16, dtype=torch.uint8),
            torch.ones(2, 16, 16, dtype=torch.uint8),
        ),
    )
    test = p.fusion(tmp_path, weights, tmp_path, "cpu", float("inf"))
    assert set(test["test"]) == set(p.MIX)
    scores = {
        "dense": {"AP50": 0.8, "motorcycle": 0.1},
        "small": {"AP50": 0.6, "motorcycle": 0.4},
        "pyramid": {"AP50": 0.7, "motorcycle": 0.2},
    }
    idx = p.registry(weights, scores, "blend", {"detector": "pyramid"})
    assert idx["routes"]["motorcycle"] == "small"
    assert idx["routes"]["songdo"] == "dense"
    x = torch.zeros(1, 4, 16, 16, dtype=torch.uint8)
    assert torch.allclose(
        p.route(idx, weights, "urban_paired", x).sum(1), torch.ones(1, 16, 16)
    )
    with pytest.raises(ValueError):
        p.route(idx, weights, "urban_thermal", x)
    weights["thermal"].write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        p.route(idx, weights, "urban_thermal", x[:, :1])


def test_inputs(tmp_path):
    banks = {}
    for k in run.DATA:
        root = tmp_path / k
        root.mkdir()
        run.write(root / "ready.json", {"source": "v", "assets": {}})
        banks[k] = root
    files = {}
    for k, (_, bank) in run.PARENTS.items():
        folder = tmp_path / "parents" / k
        folder.mkdir(parents=True)
        path = folder / "best.safetensors"
        path.write_bytes(k.encode())
        files[k] = path
        run.write(
            folder / "fit.json",
            {
                "config": {"task": k, "data": run.digest(banks[bank] / "ready.json")},
                "sha": run.digest(path),
            },
        )
    assert run.validate("v", banks, files, float("inf"))["source"] == "v"
    files["dense"].write_bytes(b"bad")
    with pytest.raises(ValueError):
        run.validate("v", banks, files, float("inf"))


def test_pair():
    hashes = []
    for stage in ("prepare", "queue"):
        cells = json.loads(
            (ROOT / "notebooks" / f"kaggle_renew711_{stage}.ipynb").read_text()
        )["cells"]
        assert all(not c.get("outputs") for c in cells)
        code = "".join(cells[-1]["source"])
        compile(code, "cell", "exec")
        ns = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        }
        assert "renew711.run" in ns["RUNNER"]
        hashes.append(ns["SOURCE"])
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(ns["PAYLOAD"]))) as z:
            assert all(n.endswith(".py") for n in z.namelist())
            for f in (ROOT / "experiments/renew711").glob("*.py"):
                assert z.read("renew711/" + f.name).decode() == f.read_text()
    assert hashes[0] == hashes[1]


def test_lighting_order():
    x = torch.zeros(4, 3, 32, 32, dtype=torch.uint8)
    x[::2] = 210
    policy = {"cut": 120, "dim": "small", "bright": "dense"}

    def loader(k):
        return lambda batch: [k] * len(batch)

    assert p.adaptive(policy, x, loader, "cpu") == ["dense", "small"] * 2
