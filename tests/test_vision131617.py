import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import vision1012 as older
import vision131617 as v
from safetensors.torch import save_file
from vision131617.model import detect, starts

from tools import model_registry_v2 as registry


def test_windows_and_class_merge():
    assert starts(250) == [0]
    assert starts(901) == [0, 194, 389]

    def net(x):
        origin = int(x[0, 0, 0, 0] * 255)
        return [
            {
                "boxes": torch.tensor([[105.0 - origin, 4, 118.0 - origin, 20]]),
                "scores": torch.tensor([0.7]),
                "labels": torch.tensor([4]),
            }
        ]

    x = torch.zeros((3, 400, 612), dtype=torch.uint8)
    x[0, 0, 100] = 100
    d = detect(net, x, "cpu", True)
    assert d["boxes"] == [[105, 4, 118, 20]]
    assert v.vehicles(d)["labels"] == [1]


def test_queue_and_registry(tmp_path, monkeypatch):
    class Toy(torch.nn.Module):
        def __init__(self, *args):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(0.9))

        def forward(self, x, y=None):
            if y is not None:
                return {"loss": self.p**2}
            return [
                {
                    "boxes": torch.tensor([[1.0, 2.0, 11.0, 12.0]]),
                    "labels": torch.tensor([4]),
                    "scores": self.p.detach().reshape(1),
                }
                for _ in x
            ]

    monkeypatch.setattr(v, "Detector", Toy)

    def get(*args):
        return {
            "x": torch.zeros(2, 3, 512, 512, dtype=torch.uint8),
            "rows": [{"boxes": [[4, 1, 2, 11, 12]]}] * 2,
        }

    monkeypatch.setattr(v, "get", get)
    monkeypatch.setattr(older, "get", get)
    v.write(tmp_path / "ready.json", {"clips": ["A"]})
    save_file({"x": get()["x"]}, str(tmp_path / "full-A.safetensors"))
    v.write(tmp_path / "full-A.json", {"rows": [{"gt": [[31, 1, 2, 10, 10]]}] * 2})
    for lane in (0, 1):
        device = torch.device("cpu")
        with monkeypatch.context() as m:

            def stop(*args):
                raise v.Pause()

            m.setattr(older, "evaluate", stop)
            v.execute(tmp_path, tmp_path, lane, device, float("inf"))
        assert (tmp_path / f"13-{v.KINDS[lane]}" / "resume.pt").exists()
        v.execute(tmp_path, tmp_path, lane, device, float("inf"))
        v.execute(tmp_path, tmp_path, lane, device, float("inf"))
    v.summarize(tmp_path)
    assert v.load(tmp_path / "summary.json")["17-context"]["vehicle_AP50"] == 1
    index = registry.build(vision=[tmp_path])
    assert len(registry.detectors(index)) == 2
    path = tmp_path / "13-fcos" / "epoch-02.safetensors"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        registry.build(vision=[tmp_path])


def test_prepare_reuses_verified_files(tmp_path, monkeypatch):
    train, ext, bank = (tmp_path / name for name in ("train", "ext", "bank"))
    for folder in (train, ext, bank):
        folder.mkdir()
    clips = [f"M08{i}" for i in range(9)]
    for root, keys in [
        (train, ["drone-train", "drone-validation", "drone-test"]),
        (ext, ["full-" + c for c in clips]),
    ]:
        assets = {}
        for key in keys:
            data = root / (key + ".safetensors")
            data.write_bytes(b"data")
            meta = root / (key + ".json")
            v.write(meta, {"sha": v.digest(data), "rows": [{}]})
            for p in (data, meta):
                assets[p.name] = v.digest(p)
        if root == train:
            base = root / "base.pth"
            base.write_bytes(b"test")
            assets[base.name] = v.digest(base)
            monkeypatch.setitem(v.WEIGHTS, "det", (base.name, assets[base.name]))
        v.write(root / "ready.json", {"assets": assets, "splits": {"test": clips}})
    with pytest.raises(v.Pause):
        v.prepare(bank, "v", 0, train, ext)
    v.prepare(bank, "v", float("inf"), train, ext)
    (bank / "base.pth").write_bytes(b"broken")
    v.prepare(bank, "v", float("inf"), train, ext)
    assert (bank / "base.pth").read_bytes() == b"test"
