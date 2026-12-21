import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_sensors_notebooks():
    from build_dg import build

    hashes = []
    for train in (False, True):
        name = "queue" if train else "prepare"
        nb = json.loads((ROOT / "notebooks" / f"sensors_{name}.ipynb").read_text())
        assert nb == build(train, sensors=True)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        assert "from sensors import run" in code
        assert 'run_dir = root/"sensors-v1"/"data"' in code if not train else 'run_dir = root/"sensors-v1"/"data"' not in code
        assert "run_logged([python" in code
        assert "cache/ready.json" not in code and "smart-budget" not in code
        hashes.append(next(line for line in code.splitlines() if line.startswith("SOURCE_SHA=")))
        if train:
            assert env["GPU"] == ("L4", "A100", "G4") and env["MINUTES"] == 90
            assert env["RUN_ID"] == "sensors01" and "HL_PAUSE" in code
            assert "sensors-v1/data/ready.json" in code and "runtime.unassign()" in code
        else:
            assert env["GPU"] == "CPU"
    assert hashes[0] == hashes[1]


def test_grouped_split():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from sensors.data import group_split, PARTS

    a = np.arange(1000, dtype=np.float32).repeat(2).reshape(-1, 1)
    for keys in [PARTS, PARTS[:2]]:
        parts = group_split(a, a, keys)
        groups = [set(x.flatten()) for x, _ in parts.values()]
        assert all(groups) and sum(map(len, groups)) == 1000
        assert sum(len(x) for x, _ in parts.values()) == 2000


def test_sensors_resumable_pilot(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import sensors
    from sensors import execute, EXPERTS, PARTS, Pause, load
    from openaerialai.tracks.prepare import _save

    assert list(EXPERTS) == ["sar", "thermal", "temporal"]
    bank = tmp_path / "data"
    out = tmp_path / "run"
    ready = {"tasks": {}}
    for task, shape in [("sar", (2, 32, 32)), ("thermal", (1, 64, 80)), ("temporal", (1, 46))]:
        folder = bank / task
        folder.mkdir(parents=True)
        files = {}
        for k in PARTS:
            x = torch.randn(8, *shape)
            y = torch.arange(8) % 4
            if task == "thermal":
                y = torch.nn.functional.one_hot(y, 4).float()
            files[k] = _save(folder, k, x, y)
        ready["tasks"][task] = dict(labels=list(range(4)), files=files)
    calls = []
    original = sensors.train

    def short(*args, **kwargs):
        kwargs["config"]["epochs"] = 1
        calls.append(kwargs["config"]["kind"])
        if len(calls) == 2:
            monkeypatch.setenv("HL_PAUSE", str(tmp_path / "stop"))
            (tmp_path / "stop").touch()
        return original(*args, **kwargs)

    monkeypatch.setattr(sensors, "train", short)
    args = bank, out, ready, torch.device("cpu"), float("inf")
    with pytest.raises(Pause):
        execute(*args)
    assert (out / "sar" / "residual" / "resume.pt").exists()
    (tmp_path / "stop").unlink()
    execute(*args)
    execute(*args)
    assert len(calls) == 10
    assert load(out / "progress.json") == dict(done=9, total=9, complete=True)
    for task, row in load(out / "summary.json").items():
        assert len(row["experts"]) == 3
        assert row["selected"] == min(row["experts"], key=lambda k: row["experts"][k]["validation_loss"])
        if task == "temporal":
            assert row["experts"]["gru"]["test"]["unseen_n"] == 8
