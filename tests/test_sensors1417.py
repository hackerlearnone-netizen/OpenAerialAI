import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_pair():
    from build_kaggle_sensors1417 import build

    hashes = set()
    for train, mode in [(True, "queue"), (False, "prepare")]:
        nb = json.loads((ROOT / f"notebooks/kaggle_sensors14_17_{mode}.ipynb").read_text())
        assert nb == build(train)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        exec(code[code.index("SOURCE=") : code.index("with tempfile.TemporaryDirectory")], env)
        compile(env["RUNNER"], "run.py", "exec")
        assert env["MODE"] == mode
        assert len(json.loads(env["RECORD"])["weights"]) == 9
        hashes.add(env["SOURCE"])
    assert len(hashes) == 1


@pytest.fixture
def engine():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import sensors1417

    return sensors1417


def test_plan(engine):
    a, b = engine.jobs()
    assert len(a) == len(b) == 18 and len(set(a + b)) == 36
    record = engine.load(ROOT / "results/sensors10_13_summary.json")
    assert len(record["weights"]) == 459 and sum(x["done"] for x in record["lanes"]) == 45
    for task, data in record["tasks"].items():
        for seed, rows in data["runs"].items():
            for kind, row in rows.items():
                if kind != "router_v3":
                    assert record["weights"][f"{seed}/{task}/{kind}/best.safetensors"] == row["sha256"]


def test_abstain(engine):
    t = engine.torch
    y = t.arange(30) % 2
    z = t.nn.functional.one_hot(y).float()
    saved = {"a": {"validation": z, "test": z}}
    features = dict(train=z, validation=z, test=z + 10)
    report, pred = engine.route(saved, y, y, features, ["unseen"] * len(y), {"a": 1.0})
    assert report["coverage"] == 0 and report["retained"] is None
    assert not pred["accepted"].any()
    features["test"] = z
    other, _ = engine.route(saved, y, 1 - y, features, ["unseen"] * len(y), {"a": 1.0})
    assert other["coverage"] == 1 and other["policy"] == report["policy"]
    assert other["retained"]["accuracy"] == 0


def test_water(engine):
    import numpy as np
    from sensors1417.data import chips

    x = np.zeros((2, 512, 512))
    y = np.zeros((512, 512))
    y[:64, :64] = -1
    y[64:128] = 1
    x[:, 128:192] = np.nan
    values = [v for r, v in chips(x, y)]
    assert len(values) == 55 and sum(values) == 8


def test_resume(engine, tmp_path, monkeypatch):
    import numpy as np
    from hl import checkpoint
    from sensors1417.data import store

    t = engine.torch
    rng = np.random.default_rng(1)
    task = "multi"
    parts = {
        k: (rng.normal(size=(16, 10, 25)).astype("float32"), np.arange(16, dtype=np.int64) % 2, [k] * 16)
        for k in ["train", "validation", "test"]
    }
    info = {task: store(tmp_path / task, ["a", "b"], parts)}
    engine.write(tmp_path / "ready.json", dict(tasks=info))
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(engine, "SEEDS", [42, 137])
    monkeypatch.setattr(engine, "KINDS", {task: engine.KINDS[task]})

    def run(lane):
        engine.execute(tmp_path, out, {}, lane, t.device("cpu"), float("inf"))

    old = checkpoint.check
    count = 0

    def halt(d):
        nonlocal count
        count += 1
        if count == 4:
            raise checkpoint.Pause()

    monkeypatch.setattr(checkpoint, "check", halt)
    run(0)
    assert list(out.rglob("resume.pt"))
    monkeypatch.setattr(checkpoint, "check", old)
    run(0)
    run(1)
    engine.summarize(tmp_path, out, {})
    assert len(engine.load(out / "weights.json")) == 6 * 13
    assert "router_v4" in engine.load(out / "summary.json")[task]["stats"]


def test_pan_unseen(engine, tmp_path):
    import io
    import zipfile

    import numpy as np
    from PIL import Image
    from sensors1417.data import pan, store

    rng = np.random.default_rng(1)
    parts = {
        k: (
            rng.normal(size=(3, 1, 224, 224)).astype("float32"),
            np.arange(3, dtype=np.int64),
            ["WV3"] * 3,
        )
        for k in ["train", "validation", "test"]
    }
    old = store(tmp_path / "pan", ["water", "urban", "vegetation"], parts)
    engine.write(tmp_path / "ready.json", dict(tasks={"pan": old}))
    path = tmp_path / "pan.zip"
    with zipfile.ZipFile(path, "w") as z:
        for i, (area, label) in enumerate(
            zip(["GF1", "IN", "WV2", "WV3"], ["water", "urban", "vegetation", "water"])
        ):
            buf = io.BytesIO()
            Image.new("L", (1024, 1024), i).save(buf, format="TIFF")
            z.writestr(f"{area}/PAN_1024/1_{label}.tif", buf.getvalue())
    info = pan(path, tmp_path / "new", tmp_path, float("inf"))
    assert info["domains"]["test"] == ["GF1", "IN", "WV2"]
    assert old["support"]["train"] == info["support"]["train"]
