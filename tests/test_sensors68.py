import sys
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_pair():
    from build_kaggle_sensors68 import build

    hashes = set()
    for train, mode in [(True, "queue"), (False, "prepare")]:
        nb = json.loads((ROOT / f"notebooks/kaggle_sensors06_08_{mode}.ipynb").read_text())
        assert nb == build(train)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        exec(code[code.index("SOURCE=") : code.index("with tempfile.TemporaryDirectory")], env)
        compile(env["RUNNER"], "run.py", "exec")
        assert env["MODE"] == mode
        assert len(json.loads(env["RECORD"])["weights"]) == 24
        hashes.add(env["SOURCE"])
    assert len(hashes) == 1


@pytest.fixture
def engine():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import sensors68

    return sensors68


def test_plan_and_record(engine):
    a, b = engine.jobs()
    assert len(set(a + b)) == len(a + b) == 30
    r = engine.load(ROOT / "results/sensors04_summary.json")
    for name, sha in r["weights"].items():
        seed, t, k, _ = name.split("/")
        assert r["tasks"][t]["runs"][seed][k]["sha256"] == sha
    assert all(l["complete"] for l in r["lanes"])


def test_dedup(engine):
    import numpy as np
    from sensors68.data import clean

    d = {
        k: (np.array(v), np.arange(len(v)))
        for k, v in [("train", [1, 1, 2]), ("validation", [2, 3]), ("test", [1, 3, 4, 4])]
    }
    assert [x.tolist() for x, _ in clean(d).values()] == [[1, 2], [3], [4]]


def test_features(engine):
    from sensors68.models import tokens, classifier

    t = engine.torch
    ids = tokens(t.zeros(3, 46))
    assert ids.shape == (3, 47) and (ids[:, -1] == 1).all() and (ids[:, :-1] >= 2).all()
    for kind, width in [("tiny", 512), ("small", 1024)]:
        assert classifier(None, "crop", kind, 24)(t.randn(5, width)).shape == (5, 24)


def test_recovery(engine, tmp_path, monkeypatch):
    t = engine.torch
    cfg = dict(task="crop", kind="tiny", batch=4, epochs=2, lr=0.001, seed=42)
    d = {k: (t.randn(12, 3), t.arange(12) % 2) for k in ("train", "validation")}

    def run():
        net = t.nn.Linear(3, 2)
        return engine.fit(net, d, tmp_path, cfg, t.device("cpu"), float("inf"))

    with monkeypatch.context() as ctx:

        def interrupt(*args):
            raise engine.Pause()

        ctx.setattr(engine, "predict", interrupt)
        with pytest.raises(engine.Pause):
            run()
    assert t.load(tmp_path / "resume.pt", weights_only=True)["offset"] == 12
    assert len(run()["history"]) == 2
    assert len(list(tmp_path.glob("epoch*.safetensors"))) == 2


def test_aggregation(engine, tmp_path):
    from sensors02.training import atomic
    from openaerialai.tracks.prepare import _save

    t = engine.torch
    bank = tmp_path / "bank"
    bank.mkdir()
    tasks = {}
    for task in ["crop", "breizh", "sar"]:
        (bank / task).mkdir()
        tasks[task] = dict(
            files={
                s: _save(bank / task, s, t.randn(10, 2), t.arange(10) % 2)
                for s in ["validation", "test"]
            }
        )
    engine.write(bank / "ready.json", dict(tasks=tasks))
    for lane in engine.jobs():
        for task, k, seed in lane:
            f = tmp_path / str(seed) / task / k
            f.mkdir(parents=True)
            if task == "detection":
                test = dict(AP50=0.6, flir=dict(AP50=0.4))
                p = f / "detections.json"
                engine.write(p, [])
            else:
                p = f / "pred.safetensors"
                atomic(dict(validation=t.randn(10, 2), test=t.randn(10, 2)), p)
                test = dict(accuracy=0.4)
            best = f / "best.safetensors"
            atomic(dict(x=t.randn(1)), best)
            engine.write(f / "fit.json", dict(history=[]))
            engine.write(
                f / "result.json",
                dict(test=test, sha256=engine.digest(best), predictions=engine.digest(p)),
            )
    engine.summarize(bank, tmp_path, engine.load(ROOT / "results/sensors04_summary.json"))
    assert len(engine.load(tmp_path / "weights.json")) == 30
    assert engine.load(tmp_path / "summary.json")["detection"]["stats"]["flir"]["mean"] == pytest.approx(
        0.4
    )
