import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


@pytest.mark.parametrize("name", ["prepare", "queue"])
def test_snapshot(name):
    from build_dg import build

    train = name == "queue"
    notebook = json.loads((ROOT / "notebooks" / f"maps_{name}.ipynb").read_text())
    assert notebook == build(train, maps=True)
    settings, code = ["".join(c["source"]) for c in notebook["cells"][1:]]
    env = {}
    exec(settings, env)
    with pytest.raises(PermissionError):
        exec(code, env)
    assert "from maps import run" in code and "smart-budget" not in code
    assert "maps-v1/data/ready.json" in code and "pycocotools" in code
    if train:
        assert env["GPU"] == ("L4", "A100", "G4") and env["RUN_ID"] == "maps01"
        assert env["MINUTES"] == 90 and "HL_PAUSE" in code and "runtime.unassign()" in code
    else:
        assert "rasterio" in code and env["GPU"] == "CPU"


def test_maps_g4_resume(tmp_path, monkeypatch, torch):
    import maps

    data = tmp_path / "maps-v1" / "data"
    data.mkdir(parents=True)
    ready = dict(source="445c236e2edc78cf0e3368309175e31445311ab60380fffd9fd2ffe82a024849")
    maps.write(data / "ready.json", ready)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    devices = ["NVIDIA L4", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA A100-SXM4-40GB"]
    for name in devices:
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: name)
        maps.run("maps", tmp_path, tmp_path, float("inf"), "new")
    sessions = maps.load(data.parent / "runs" / "maps01" / "sessions.json")
    assert [s["gpu"] for s in sessions] == devices
    maps.write(data / "ready.json", dict(ready, land="changed"))
    with pytest.raises(ValueError, match="Incompatible run ID"):
        maps.run("maps", tmp_path, tmp_path, float("inf"), "new")


@pytest.fixture
def torch():
    t = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("sklearn")
    return t


def test_letterbox_and_flip(torch):
    from maps.data import HEIGHT, WIDTH, letterbox
    from maps.evaluation import original
    from maps.models import target
    from PIL import Image

    x, boxes, shape = letterbox(
        Image.new("RGB", (100, 150)), "10,5,20,40,1,6,0,0,\n0,0,10,5,0,0,0,0\n200,0,10,5,1,3,0,0"
    )
    assert x.shape == (3, HEIGHT, WIDTH) and len(boxes) == 1
    assert original(boxes[0][1:], shape) == pytest.approx([10, 5, 30, 45])
    t = target(["img", boxes, shape], "cpu", True)
    assert t["labels"].item() == 6 and t["boxes"][0, 0].item() == pytest.approx(WIDTH - boxes[0][3])
    assert target(["img", [], shape], "cpu")["boxes"].shape == (0, 4)


def test_metrics(torch):
    pytest.importorskip("pycocotools")
    from maps.evaluation import coco

    rows = [["img", [[6, 5, 5, 15, 25]], [100, 100, 100, 100, 0, 0]]]
    assert coco(rows, [])["AP50"] == 0
    metrics = coco(rows, [dict(image_id=0, category_id=6, score=0.98, bbox=[5, 5, 10, 20])])
    assert metrics["per_class"]["truck"] == pytest.approx(1)
    assert metrics["per_class"]["car"] is None and metrics["mAP"] == pytest.approx(1)


def test_maps_resume(torch, tmp_path):
    from maps import Pause, execute

    stages = dict.fromkeys(["land", "drone", "burn"])
    calls = []

    def stage(name, folder):
        calls.append(name)
        if len(calls) == 2:
            raise Pause()
        return dict(name=name)

    with pytest.raises(Pause):
        execute(tmp_path, stages, float("inf"), stage)
    execute(tmp_path, stages, float("inf"), stage)
    execute(tmp_path, stages, float("inf"), stage)
    assert calls == ["land", "drone", "drone", "burn"]
    assert set(json.loads((tmp_path / "summary.json").read_text())) == set(stages)


def test_land_pair(torch):
    pytest.importorskip("rasterio")
    import io

    from maps.data import SIDE, land_pair
    from PIL import Image

    def image(mode, n, fmt):
        buf = io.BytesIO()
        Image.new(mode, (40, 32), n).save(buf, format=fmt)
        return buf.getvalue()

    im = image("RGB", 0, "JPEG")
    x, y = land_pair(im, image("L", 4, "TIFF"))
    assert x.shape == (3, SIDE, SIDE) and y.unique().tolist() == [4]
    with pytest.raises(ValueError):
        land_pair(im, image("L", 5, "TIFF"))


def test_rgb_predict(torch):
    from maps.inference import predict_image
    from PIL import Image

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.roi_heads = torch.nn.Linear(1, 1)

        def forward(self, x):
            return [
                dict(
                    boxes=torch.tensor([[0, 8, 768, 440], [3, 4, 5, 6]]),
                    scores=torch.tensor([0.9, 0.02]),
                    labels=torch.tensor([6, 2]),
                )
            ]

    im = Image.new("RGB", (1920, 1080))
    detected = predict_image(Detector(), im)
    assert len(detected) == 1 and detected[0]["label"] == "truck"
    assert detected[0]["xyxy"] == [0, 0, 1920, 1080]


@pytest.mark.parametrize("task", ["land", "drone"])
def test_fit_loop(torch, task, tmp_path):
    pytest.importorskip("pycocotools")
    from types import SimpleNamespace

    from arena.batching import AutoBatch
    from maps.runner import fit

    torch.set_num_threads(1)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Conv2d(3, 2, 1)
            self.backbone = SimpleNamespace(body=self.encoder)

        def forward(self, x, targets=None):
            z = self.encoder(x.float())
            if task == "land":
                return z
            if self.training:
                return dict(box=z.square().mean())
            return [
                dict(
                    boxes=torch.tensor([[5, 5, 15, 25]]),
                    scores=torch.tensor([0.9]),
                    labels=torch.tensor([6]),
                )
                for _ in x
            ]

    class Stub(AutoBatch):
        def select(self, phase, *args):
            self.report[phase] = dict(size=2)

    auto = object.__new__(Stub)
    auto.report = {}
    auto.deadline = float("inf")
    y = (
        torch.ones(3, 16, 16, dtype=torch.uint8)
        if task == "land"
        else [["a", [[6, 5, 5, 15, 25]], [100, 100, 100, 100, 0, 0]]] * 3
    )
    data = {s: (torch.rand(3, 3, 16, 16), y) for s in ("train", "validation")}
    report = fit(Tiny(), data, ["a", "b"], task, tmp_path, auto, auto.deadline)
    assert len(report["history"]) == report["config"]["epochs"]
