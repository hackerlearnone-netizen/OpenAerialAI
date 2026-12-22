import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_pair():
    from build_kaggle_sensors913 import build

    hashes = set()
    for train, mode in [(True, "queue"), (False, "prepare")]:
        nb = json.loads((ROOT / f"notebooks/kaggle_sensors09_13_{mode}.ipynb").read_text())
        assert nb == build(train)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        exec(code[code.index("SOURCE=") : code.index("with tempfile.TemporaryDirectory")], env)
        compile(env["RUNNER"], "run.py", "exec")
        assert env["MODE"] == mode
        assert len(json.loads(env["RECORD"])["runs"]["weights"]) == 423
        hashes.add(env["SOURCE"])
    assert len(hashes) == 1


@pytest.fixture
def engine():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import sensors913

    return sensors913


def test_plan(engine):
    for thermal, n in [(True, 48), (False, 45)]:
        a, b = engine.jobs(thermal)
        assert len(a + b) == len(set(a + b)) == n
        assert not (set(a) & set(b))
        assert all(len(v) <= 3 for v in engine.KINDS.values())
    for name, n in [("05", 21), ("68", 30)]:
        d = engine.load(ROOT / f"results/sensors{name}_summary.json")
        assert sum(r["done"] for r in d["lanes"]) == n
        for key, sha in d["weights"].items():
            seed, t, k, f = key.split("/")
            if f == "best.safetensors":
                r = d["tasks"][t]["runs"][seed]
                assert r.get("models", r)[k]["sha256"] == sha


def test_router_domains_and_cost(engine):
    from sensors913.router import route

    t = engine.torch
    y = t.arange(80) % 2
    z = t.nn.functional.one_hot(y, 2).float() * 6
    z[40:] = z[40:].flip(1)
    saved = {k: dict(validation=v, test=v) for k, v in {"a": z, "b": z.flip(1), "slow": z}.items()}
    domains = {k: ["x"] * 40 + ["y"] * 40 for k in ("test", "validation")}

    def run(target):
        return route("pan", saved, y, target, domains, dict(a=1, b=1, slow=3))

    r = run(y)
    assert r["test"]["accuracy"] == 1 and r["estimated_ms"] == 1
    flipped = run(1 - y)
    for source, name in zip(["x", "y"], ["a", "b"]):
        assert r["sources"][source]["order"] == flipped["sources"][source]["order"] == [name]


def test_thermal_policy(engine, tmp_path):
    engine.write(tmp_path / "initial.json", dict(hit=0.8, flir=0.05))
    engine.write(tmp_path / "epoch-01.json", dict(scores=dict(hit=0.7, flir=0.3)))
    row = dict(epoch=1, test=dict(AP50=0.5, flir=dict(AP50=0.4)))
    policy = engine.detector_policy(tmp_path, row, dict(AP50=0.9, flir=dict(AP50=0.01)))
    assert policy["sources"] == dict(hit="parent", flir="mixed")
    assert policy["test"] == dict(AP50=0.9, flir=dict(AP50=0.4))


def test_shapes(engine):
    t = engine.torch
    for task, c, shape in [
        ("lidar", 2, (5, 96)),
        ("pan", 3, (1, 64, 64)),
        ("multi", 7, (10, 25)),
        ("crop", 24, (1, 46)),
    ]:
        for k in engine.KINDS[task]:
            if k in ("tiny", "small"):
                continue
            net = engine.build(None, task, k, 42, c)
            assert net(t.randn(3, *shape)).shape == (3, c)


def test_resume(engine, tmp_path, monkeypatch):
    t = engine.torch
    d = {k: (t.randn(16, 3), t.arange(16) % 2) for k in ("train", "validation")}
    cfg = dict(task="pan", kind="raw", batch=4, epochs=2, lr=0.001, seed=42, parent=None)

    def run(folder):
        t.manual_seed(42)
        return engine.fit(t.nn.Linear(3, 2), d, folder, cfg, t.device("cpu"), float("inf"))

    ref = run(tmp_path / "ref")
    folder = tmp_path / "run"
    with monkeypatch.context() as ctx:

        def pause(*args):
            raise engine.Pause()

        ctx.setattr(engine, "predict", pause)
        with pytest.raises(engine.Pause):
            run(folder)
    assert t.load(folder / "resume.pt", weights_only=True)["offset"] == 16
    assert run(folder)["history"] == ref["history"]
    assert len(list(folder.glob("epoch*.safetensors"))) == 2


def test_report(engine, tmp_path):
    import numpy as np
    from sensors913.data import store

    x = np.random.default_rng(3).normal(size=(3, 30, 5, 96)).astype(np.float32)
    info = store(
        tmp_path / "lidar",
        ["other", "ground"],
        {k: (v, np.arange(30) % 2, ["lidar"] * 30) for k, v in zip(("train", "validation", "test"), x)},
    )
    engine.write(tmp_path / "ready.json", dict(tasks={"lidar": info}))
    for seed in engine.SEEDS:
        for kind in engine.KINDS["lidar"]:
            f = tmp_path / str(seed) / "lidar" / kind
            f.mkdir(parents=True)
            pred = f / "pred.safetensors"
            engine.atomic({k: engine.torch.randn(30, 2) for k in ("validation", "test")}, pred)
            best = f / "best.safetensors"
            engine.snapshot(engine.torch.nn.Linear(2, 2), best)
            engine.write(f / "fit.json", dict(history=[]))
            engine.write(
                f / "result.json",
                dict(
                    ms=1.0,
                    sha256=engine.digest(best),
                    predictions=engine.digest(pred),
                    test=dict(macro_f1=0.5),
                ),
            )
    engine.summarize(tmp_path, tmp_path, {})
    assert "router_v3" in engine.load(tmp_path / "summary.json")["lidar"]["stats"]


def test_pan_source_holdouts(engine, tmp_path):
    from sensors913.data import pan
    from openaerialai.tracks.prepare import _save

    t = engine.torch
    old = tmp_path / "old"
    (old / "pan").mkdir(parents=True)
    files = {}
    for k in ("train", "validation", "test"):
        files[k] = _save(old / "pan", k, t.randn(90, 1, 8, 8), t.arange(90) % 3)
    engine.write(
        old / "ready.json",
        dict(version="03", source="03", tasks=dict(pan=dict(files=files, labels=["a", "b", "c"]))),
    )
    record = dict(cpu_source="03", cpu_sha=engine.digest(old / "ready.json"))
    info = pan(old, tmp_path / "mixed", record)
    assert all(set(d) == {"WV3", "WV4"} for d in info["domains"].values())
    assert sum(map(len, info["domains"].values())) == 270


def test_mixed_detector_input(engine, tmp_path):
    import io

    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    from PIL import Image
    from sensors913.data import thermal_split

    buf = io.BytesIO()
    Image.new("L", (320, 256), 128).save(buf, "PNG")
    sample = dict(
        image=dict(bytes=buf.getvalue()),
        width=320,
        height=256,
        image_id=0,
        objects=dict(category=[1, 2, 3, 4], bbox=[[10, 20, 5, 8]] * 4),
    )
    source = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([sample, sample]), source)
    result = thermal_split(source, tmp_path, "train", set(), float("inf"))
    assert result["count"] == 1
    boxes = engine.load(tmp_path / "flir_train.json")[0][1]
    assert [b[0] for b in boxes] == [3, 2, 1]
    assert boxes[0][1:] == [20, 40, 30, 56]
