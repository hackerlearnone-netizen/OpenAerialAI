import json
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_payload():
    from build_kaggle_sensors05 import build

    nb = json.loads((ROOT / "notebooks/kaggle_sensors05.ipynb").read_text())
    assert nb == build()
    settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
    env = {}
    exec(settings, env)
    with pytest.raises(PermissionError):
        exec(code, env)
    exec(code[code.index("SOURCE=") : code.index("with tempfile.TemporaryDirectory")], env)
    compile(env["RUNNER"], "run.py", "exec")
    assert len(json.loads(env["RECORD"])["weights"]) == 9


@pytest.fixture
def engine():
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    import sensors05

    return sensors05


def test_lanes_and_scores(engine):
    a, b = engine.jobs()
    assert len(set(a + b)) == len(a + b) == 21
    t = engine.torch
    score = engine.scores(t.tensor([[2.0, 1.0]] * 4), t.tensor([0, 0, 0, 1]))
    assert score["recall"] == [1, 0]
    assert score["macro_f1"] == pytest.approx(3 / 7)


def test_resume_mid_epoch(engine, tmp_path, monkeypatch):
    t = engine.torch
    x = t.arange(24).reshape(8, 3).float() / 24
    data = dict(train=(x, t.arange(8) % 2), validation=(x, t.arange(8) % 2))
    cfg = dict(task="pan", kind="cnn", lr=0.003, start=0, limit=3, patience=6, batch=2)

    def run(folder):
        t.manual_seed(42)
        net = t.nn.Linear(3, 2)
        folder.mkdir(exist_ok=True)
        return engine.optimize(net, data, folder, cfg, float("inf"))

    ref = run(tmp_path / "ref")
    folder = tmp_path / "resume"
    checks = iter([False, True])

    def pause(deadline):
        if next(checks):
            raise engine.Pause()

    with monkeypatch.context() as m:
        m.setattr(engine, "check", pause)
        with pytest.raises(engine.Pause):
            run(folder)
    assert t.load(folder / "resume.pt", weights_only=True)["offset"] == 2
    assert run(folder)["history"] == ref["history"]
    for i in range(1, 4):
        name = f"epoch-{i:02d}.safetensors"
        assert (folder / name).read_bytes() == (tmp_path / "ref" / name).read_bytes()
