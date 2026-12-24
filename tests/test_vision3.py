import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))


def test_change_labels():
    pytest.importorskip("torch")
    import numpy as np
    from vision3.data import change_labels

    mask = np.array([[0, 1, 156, 254, 255]], dtype=np.uint8)
    assert change_labels(mask).tolist() == [[False, True, True, True, True]]
    with pytest.raises(ValueError, match="Unexpected change labels"):
        change_labels(np.array([[0, 127]], dtype=np.uint8))


def test_pair():
    from build_kaggle_vision3 import build

    hashes = set()
    for flag, mode in [(False, "prepare"), (True, "queue")]:
        nb = json.loads((ROOT / f"notebooks/kaggle_vision3_{mode}.ipynb").read_text())
        assert nb == build(flag)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        exec(code[code.index("SOURCE=") : code.index("with tempfile.TemporaryDirectory")], env)
        compile(env["RUNNER"], "run.py", "exec")
        hashes.add(env["SOURCE"])
        assert env["MODE"] == mode and env["MINUTES"] == (90 if flag else 180)
    assert len(hashes) == 1


@pytest.fixture
def v():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("sklearn")
    import vision3

    return vision3


def test_queues_and_models(v):
    t = v.torch
    jobs = sum(v.LANES, ())
    assert len(set(jobs)) == len(jobs) == 9
    for task, k in jobs:
        if task == "drone":
            continue
        model = v.build(None, task, k)
        x = t.rand(2, 6, 24, 24)
        z = model(x)
        y = t.full((2, 24, 24), 255, dtype=t.long)
        assert v.dense_loss(z, y) == 0
        y[:, 0] = 1
        v.dense_loss(z, y).backward()
        if k == "siamese":
            assert t.equal(z, model(t.cat([x[:, 3:], x[:, :3]], 1)))
        if k in ("sar", "optical"):
            x[:, 2:] = 0 if k == "sar" else x[:, 2:]
            if k == "optical":
                x[:, :2] = 0
            assert t.equal(z, model(x))


def test_small(v):
    from PIL import Image
    from vision3.data import native

    text = "10,20,12,8,1,4,0,0\n60,60,40,40,1,4,0,0\n0,0,3,3,0,0,0,0"
    im, row = native(Image.new("RGB", (512, 512)), text, v.np.random.default_rng(0), False)
    assert im[0, 1, 1] == 114 and len(row["boxes"]) == 2
    p = [dict(boxes=[[10, 20, 22, 28]], labels=[4], scores=[0.7])]
    assert v.ap50([row], p, True)["mean"] == 1
    assert 0.5 < v.ap50([row], p, False)["mean"] < 0.51
    p[0]["labels"] = [1]
    assert v.ap50([row], p, True)["mean"] == 0


def test_paired_grid(v, tmp_path, monkeypatch):
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from vision3 import data

    manifest = tmp_path / "list"
    manifest.write_text("A_S1Hand.tif,A_LabelHand.tif\n")
    for tag, c, n, value in [
        ("S1Hand", 2, 512, -15),
        ("S2Hand", 13, 256, 4000),
        ("LabelHand", 1, 512, 1),
    ]:
        with rasterio.open(
            tmp_path / ("A_" + tag + ".tif"),
            "w",
            driver="GTiff",
            count=c,
            width=n,
            height=n,
            dtype="int16",
            crs="EPSG:32630",
            transform=rasterio.transform.from_origin(100, 1000, 512 / n, 512 / n),
        ) as dst:
            dst.write(np.full((c, n, n), value, np.int16))

    def download(cache, url, *args):
        return manifest if url.endswith("csv") else tmp_path / url.split("/")[-1]

    monkeypatch.setattr(data, "download", download)
    d, rows, _ = data.fusion(tmp_path, "train", float("inf"))
    assert rows[0]["valid"] == 512**2 and d["x"].shape == (1, 6, 512, 512)
    assert abs(float(d["x"][0, 3, 0, 0]) - 0.4) < 0.001


def test_pause_and_recover(v, tmp_path, monkeypatch):
    from hl import checkpoint

    t = v.torch
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(
        v,
        "LANES",
        ((("fusion", "sar"), ("fusion", "early")), (("fusion", "optical"), ("fusion", "gated"))),
    )
    d = dict(x=t.rand(5, 6, 16, 16), y=t.randint(0, 2, (5, 16, 16)))
    monkeypatch.setattr(v, "get", lambda *args: d)

    def run(i):
        v.execute(tmp_path, out, i, t.device("cpu"), float("inf"))

    calls = 0

    def halt(deadline):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise checkpoint.Pause()

    with monkeypatch.context() as m:
        m.setattr(checkpoint, "check", halt)
        run(0)
    saved = t.load(next(out.rglob("resume.pt")), weights_only=True)
    assert saved["offset"] == 4
    run(0)
    run(1)
    v.summarize(out)
    assert len(v.load(out / "weights.json")) == 52
    assert "comparison" in v.load(out / "summary.json")["fusion"]
    monkeypatch.setattr(v, "trial", lambda *a: pytest.fail("retrained"))
    run(0)
    next(out.rglob("epoch-01.safetensors")).write_bytes(b"broken")
    with pytest.raises(ValueError, match="Changed weights"):
        v.summarize(out)
