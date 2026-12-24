import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_pair():
    from build_kaggle_sensors1822 import build

    hashes = set()
    for train, mode in [(True, "queue"), (False, "prepare")]:
        nb = json.loads((ROOT / f"notebooks/kaggle_sensors18_22_{mode}.ipynb").read_text())
        assert nb == build(train)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        exec(code[code.index("SOURCE=") : code.index("with tempfile.TemporaryDirectory")], env)
        compile(env["RUNNER"], "run.py", "exec")
        assert env["MODE"] == mode
        assert len(json.loads(env["RECORD"])["cpu_sha"]) == 64
        hashes.add(env["SOURCE"])
    assert len(hashes) == 1


@pytest.fixture
def engine():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import sensors1822

    return sensors1822


def test_public():
    from build_sensor_registry import catalog

    rec = json.loads((ROOT / "results/sensors14_17_summary.json").read_text())
    assert sum(x["done"] for x in rec["lanes"]) == 36
    assert len(rec["weights"]) == 360
    assert catalog() == json.loads((ROOT / "results/model_registry.json").read_text())
    assert len(catalog()["models"]) == 190


def test_unshared_spectra(engine):
    import numpy as np
    from sensors1822.data import unshared_spectra

    rows = np.array([[0, 0], [1, 2], [1, 2], [0, 0], [2, 1], [0, 0]])
    ids = np.array([0, 0, 0, 2, 1, 1])
    assert unshared_spectra(rows, ids).tolist() == [False, True, True, False, True, False]


def test_plan(engine):
    a, b = engine.jobs()
    assert [len(a), len(b)] == [23, 22]
    assert len(set(a + b)) == 45
    for task, kinds in engine.KINDS.items():
        n, shape = dict(
            multi=(9, (10, 25)),
            pan=(3, (1, 64, 64)),
            lidar=(2, (5, 96)),
            sar=(2, (2, 32, 32)),
            hyper=(16, (204, 1)),
        )[task]
        for k in kinds:
            model = engine.build(task, k, n)
            z = model(engine.torch.randn(2, *shape))
            z.sum().backward()
            assert z.shape[:2] == (2, n)


def test_calibration_and_shift(engine):
    t = engine.torch
    from sensors1822.router import folds, route

    n = 160
    y = t.arange(n) % 2
    z = t.nn.functional.one_hot(y).float()
    saved = {k: dict(validation=q, test=q) for k, q in [("a", z), ("b", 1 - z)]}
    features = dict(train=z, validation=z, test=z + 100)
    domains = dict(validation=["source"] * n, test=["new"] * n)
    a, p = route("pan", saved, y, y, domains, features)
    assert a["coverage"] == 0 and a["retained"] is None
    assert a["policy"]["experts"] == ["a"]
    y2 = y.clone()
    y2[folds(n)[0]] = 1 - y2[folds(n)[0]]
    b, _ = route("pan", saved, y2, 1 - y, domains, features)
    assert a["policy"] == b["policy"]
    assert a["test"]["accuracy"] == 1 and b["test"]["accuracy"] == 0


def test_resume_registry_and_pixels(engine, tmp_path, monkeypatch):
    t = engine.torch
    from hl import checkpoint
    from sensors1822.registry import restore

    from openaerialai.tracks.prepare import _save

    folder = tmp_path / "sar"
    folder.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    info = dict(labels=["dry", "water"], domains={}, files={}, support={})
    for split in ("train", "validation", "test"):
        x = t.randn(16, 2, 16, 16)
        y = (x[:, 0] > 0).byte()
        y[:, :, 0] = 255
        info["domains"][split] = ["source"] * 16
        info["files"][split] = _save(folder, split, x, y)
        info["support"][split] = [int((y == i).sum()) for i in range(2)]
    engine.write(tmp_path / "ready.json", dict(source="test", tasks=dict(sar=info)))
    monkeypatch.setattr(engine, "KINDS", dict(sar=("local",)))
    monkeypatch.setattr(engine, "SEEDS", [42, 137])

    def run(lane):
        engine.execute(tmp_path, out, {}, lane, t.device("cpu"), float("inf"))

    calls = 0

    def stop(d):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise checkpoint.Pause()

    with monkeypatch.context() as m:
        m.setattr(checkpoint, "check", stop)
        run(0)
    assert t.load(next(out.rglob("resume.pt")), weights_only=True)["offset"] == 8
    run(0)
    run(1)
    engine.summarize(tmp_path, out, {})
    assert len(engine.load(out / "weights.json")) == 22
    assert engine.load(out / "summary.json")["sar"]["runs"]["42"]["router_v5"]["n"] == 16 * 16 * 15
    key = "42/sar/local"
    net = restore(out, key)
    expected = engine.load_file(str(out / key / "pred.safetensors"))["test"]
    t.testing.assert_close(net(x), expected)
    from sensors1822.registry import predict_router

    probabilities, keep = predict_router(out, "42/sar", x, ["source"] * len(x))
    replay = engine.load_file(str(out / "42/sar/router_v5.safetensors"))
    t.testing.assert_close(probabilities.movedim(1, -1)[y != 255], replay["probabilities"])
    assert t.equal(keep[y != 255], replay["accepted"])
    (out / key / "best.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unverified"):
        restore(out, key)
