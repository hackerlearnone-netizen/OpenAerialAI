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
from frontier import detection as d
from frontier import sensors as s
from frontier.data import spectra


def test_oracle():
    assert d.audit([{"boxes": [[1, 1, 2, 22, 7]]}])["oracle_AP50"] == 1
    with pytest.raises(ValueError):
        d.audit([{"boxes": [[1, 1, 2, 1, 2]]}])
    for task in (*d.VEHICLES, "radar"):
        net = d.detector(task)
        net.transform.min_size = (128,)
        net.transform.max_size = 128
        losses = net(
            torch.rand(2, 3, 128, 128),
            [
                {
                    "boxes": torch.tensor([[2.0, 2.0, 25.0, 23.0]]),
                    "labels": torch.tensor([0]),
                }
            ]
            * 2,
        )
        assert torch.isfinite(sum(losses.values()))
        sum(losses.values()).backward()


@pytest.mark.parametrize("task", range(28, 36))
def test_fit(task, tmp_path, monkeypatch):
    s.write(tmp_path / "ready.json", {})
    k = s.CLASSES[task]
    num_channels = max(max(cols) for cols in s.RECIPES[task].values()) + 1
    shape = (3, num_channels, 16, 16) if task in s.DENSE else (8, num_channels)
    x = torch.rand(shape)
    y = torch.randint(k, (shape[0], *shape[2:])) if k > 1 else torch.rand(shape[0])
    monkeypatch.setattr(s, "read", lambda *_: (x, y))
    args = tmp_path, tmp_path, task, torch.device("cpu"), float("inf")
    stats, files = s.trial(*args)
    assert len(stats) == len(s.RECIPES[task])
    assert all(len(v) in (11, 25) for v in files.values())
    assert s.trial(*args)[0] == stats
    s.register(tmp_path, [task, 36])
    name, pred = s.route(tmp_path, task, x, list(range(num_channels)))
    assert name in stats and pred.shape[1] == k
    with pytest.raises(ValueError):
        s.route(tmp_path, task, x, [])
    (tmp_path / str(task) / name / "best.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError):
        s.route(tmp_path, task, x, list(range(num_channels)))


def test_alignment():
    for n in (103, 144, 191):
        assert spectra(torch.rand(2, n).numpy()).shape == (2, 64)
    assert s.metrics(torch.eye(10, dtype=torch.long), 28)["score"] == 1


def test_pair():
    for prefix in ("sensors28_36", "kaggle_renew36"):
        hashes = []
        for stage in ("prepare", "queue"):
            cells = json.loads(
                (ROOT / "notebooks" / f"{prefix}_{stage}.ipynb").read_text()
            )["cells"]
            assert not any(c.get("outputs") for c in cells)
            ns = {}
            code = "".join(cells[-1]["source"])
            compile(code, "notebook", "exec")
            for n in ast.parse(code).body:
                if (
                    isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name)
                    and n.targets[0].id in ("WORKER", "RUNNER", "SOURCE", "PAYLOAD")
                ):
                    ns[n.targets[0].id] = ast.literal_eval(n.value)
            hashes.append(ns["SOURCE"])
            runner = ns.get("WORKER", ns.get("RUNNER"))
            assert "frontier" in runner
            compile(runner, "runner", "exec")
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(ns["PAYLOAD"]))) as z:
                assert all(n.endswith(".py") for n in z.namelist())
                for f in (ROOT / "experiments/frontier").glob("*.py"):
                    assert z.read("frontier/" + f.name).decode() == f.read_text()
        assert hashes[0] == hashes[1]


def test_tile_and_boxes():
    import vehicle_e2e
    from PIL import Image

    x = torch.zeros(1, 3, 544, 960)
    y = [{"labels": torch.tensor([0]), "boxes": torch.tensor([[0.0, 0, 960, 544]])}]
    crop, targets = d.tile(x, y)
    assert crop.shape == (1, 3, 272, 480)
    assert targets[0]["boxes"].tolist() == [[0, 0, 480, 272]]

    def fake(batch):
        return [
            {
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.9]),
                "boxes": torch.tensor([[10.0, 20, 10, 20]]),
            }
            for _ in batch
        ]

    assert vehicle_e2e.predict(Image.new("RGB", (3840, 2100)), fake, None, "cpu") == []


def test_compatible_experts():
    registry = {
        "tasks": {
            "28": [
                {"name": "thermal", "validation": 0.2, "channels": [3]},
                {"name": "rgb", "validation": 0.1, "channels": [0, 1, 2]},
            ],
            "29": [{"name": "fusion", "validation": 0.3, "channels": [0, 1, 2, 3]}],
        }
    }
    assert s.compatible(registry, "urban", range(4))[0][2] == "fusion"
    assert s.compatible(registry, "urban", [3])[0][2] == "thermal"
    assert not s.compatible(registry, "forest", range(8))


def test_transfer_uses_new_detector(tmp_path, monkeypatch):
    m = d.e2e
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    for part in m.SPLITS:
        m.write(tmp_path / (part + ".json"), {"1": [{"id": 2, "xy": [1, 1]}]})

    def infer(*args, detector_factory=None):
        assert detector_factory == d.detector
        return {1: [{"xy": [1, 1], "feature": [1, 0], "score": 0.8}]}

    monkeypatch.setattr(m, "infer", infer)
    m.evaluate(
        tmp_path,
        tmp_path,
        {"dense": tmp_path},
        tmp_path,
        float("inf"),
        detector_factory=d.detector,
    )
    assert m.load(tmp_path / "summary.json")["test"]["motion"]["IDF1"] == 1


def test_rgb():
    from frontier.data import normalize_rgb

    assert normalize_rgb(torch.tensor([0.0, 255.0])).tolist() == [0.0, 1.0]
    with pytest.raises(ValueError):
        normalize_rgb(torch.tensor([65535.0]))
