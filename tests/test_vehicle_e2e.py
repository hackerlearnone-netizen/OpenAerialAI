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
import vehicle_e2e as e
from PIL import Image
from safetensors.torch import save_file
from vehicle_e2e import run as r


def test_counts():
    gt = {
        0: [{"id": 1, "xy": [1, 1]}, {"id": 2, "xy": [100, 10], "ignore": True}],
        1: [{"id": 1, "xy": [2, 2]}],
    }
    pred = [
        {"frame": 0, "track": 0, "xy": [1, 2]},
        {"frame": 0, "track": 1, "xy": [100, 10]},
        {"frame": 1, "track": 2, "xy": [4, 2]},
        {"frame": 1, "track": 3, "xy": [200, 2]},
    ]
    m = e.score(gt, pred)
    assert (m["TP"], m["FP"], m["ignored"], m["switches"]) == (2, 1, 1, 1)
    assert m["IDF1"] == 0.4
    assert e.score(gt, [])["FN"] == 2
    assert e.score(gt, [])["IDF1"] == 0


def test_pipeline():
    class Detector:
        def __call__(self, x):
            return [
                {
                    "boxes": torch.tensor([[20.0, 20, 60, 60], [20.0, 20, 60, 60]]),
                    "scores": torch.tensor([0.8, 0.7]),
                    "labels": torch.tensor([0, 1]),
                }
                for _ in x
            ]

    class Appearance:
        def __call__(self, x):
            return torch.ones(len(x), 96)

    detections = e.predict(
        Image.new("RGB", (3840, 2100)), Detector(), Appearance(), "cpu"
    )
    assert len(detections) == 9
    frames = {f: detections for f in [10, 11]}
    truth = {
        f: [{"xy": d["xy"], "id": i} for i, d in enumerate(detections)] for f in frames
    }
    for weight in e.WEIGHTS.values():
        pred = e.tracks(frames, 0.1, weight)
        assert "feature" not in pred[0]
        assert e.score(truth, pred)["IDF1"] == 1
    assert e.select(truth, {"a": {10: [], 11: []}, "b": frames})[0]["detector"] == "b"


def test_real_forward_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "SPLITS", {"validation": [1]})
    with zipfile.ZipFile(tmp_path / "frames.zip", "w") as z:
        buf = io.BytesIO()
        Image.new("RGB", (3840, 2100)).save(buf, "JPEG")
        z.writestr("1.jpg", buf.getvalue())
    for task, net in (("songdo", r.model("songdo")), ("air", r.encoder_model("air"))):
        folder = tmp_path / task
        folder.mkdir()
        path = folder / "best.safetensors"
        save_file(net.state_dict(), str(path))
        r.write(
            folder / "fit.json",
            {
                "sha": r.digest(path),
                "config": {
                    "task": task,
                    "initialization": "random",
                    "labels": r.LABELS.get(task),
                },
            },
        )
    args = (
        tmp_path,
        tmp_path,
        tmp_path / "songdo",
        tmp_path / "air",
        "songdo",
        "validation",
        "cpu",
    )
    with pytest.raises(r.Pause):
        r.infer(*args, 0)
    result = r.infer(*args, float("inf"))
    assert 1 in result
    monkeypatch.setattr(
        r, "predict", lambda *args: pytest.fail("recomputed cached frame")
    )
    assert r.infer(*args, float("inf")) == result
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        r.infer(*args, float("inf"))


def test_notebooks():
    ids = []
    for mode in ["prepare", "queue"]:
        cells = json.loads(
            (ROOT / "notebooks" / f"kaggle_vehicle_e2e_{mode}.ipynb").read_text()
        )["cells"]
        assert all(not c.get("outputs") for c in cells)
        code = "".join(cells[-1]["source"])
        ns = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        }
        compile(ns["RUNNER"], "runner", "exec")
        ids.append(ns["SOURCE"])
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(ns["PAYLOAD"]))) as z:
            assert "vehicle_e2e/run.py" in z.namelist()
            assert all(p.endswith(".py") for p in z.namelist())
    assert ids[0] == ids[1]


def test_queue_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    for part in r.SPLITS:
        r.write(tmp_path / (part + ".json"), {"1": [{"id": 10, "xy": [50, 50]}]})
    calls = []

    def infer(bank, out, folder, air_dir, task, part, device, deadline):
        if part == "test":
            assert (out / "selection.json").exists()
            assert task == "songdo"
        calls.append((task, part))
        return {
            1: [{"xy": [50, 50], "feature": [1, 0], "score": 0.4}]
            if task == "songdo"
            else []
        }

    monkeypatch.setattr(r, "infer", infer)
    args = tmp_path, tmp_path, {t: tmp_path for t in r.LANES}, tmp_path, float("inf")
    r.evaluate(*args)
    summary = r.load(tmp_path / "summary.json")
    assert summary["selection"]["threshold"] == 0.30
    assert summary["test"]["motion"]["IDF1"] == 1
    assert summary["IDF1_delta"] == 0
    calls.clear()
    r.evaluate(*args)
    assert calls == [("songdo", "test")]


def test_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "INPUT", tmp_path)
    saved = tmp_path / "old" / r.RUN / "air"
    saved.mkdir(parents=True)
    (saved / "fit.json").touch()
    assert r.unique("air/fit.json", True) is None
    incoming = tmp_path / "private" / "air"
    incoming.mkdir(parents=True)
    (incoming / "fit.json").touch()
    assert r.unique("air/fit.json", True) == incoming
