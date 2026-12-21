import base64
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


@pytest.mark.parametrize("version", ["03", "04"])
def test_notebooks(version):
    from build_kaggle_sensors34 import build

    snapshots = set()
    for train in (False, True):
        mode = "queue" if train else "prepare"
        nb = json.loads((ROOT / "notebooks" / f"kaggle_sensors{version}_{mode}.ipynb").read_text())
        assert nb == build(version, train)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        assert env["VERSION"] == version and env["MODE"] == mode
        exec(code[code.index("SOURCE=") : code.index("with tempfile.TemporaryDirectory")], env)
        raw = base64.b64decode(env["PAYLOAD"], validate=True)
        assert (
            hashlib.sha256(
                raw + env["RUNNER"].encode() + env["RECORD"].encode() + version.encode()
            ).hexdigest()
            == env["SOURCE"]
        )
        snapshots.add(env["SOURCE"])
        compile(env["RUNNER"], "run.py", "exec")
        with ZipFile(io.BytesIO(raw)) as z:
            assert "maps/models.py" in z.namelist() and "sensors34/report.py" in z.namelist()
    assert len(snapshots) == 1


@pytest.fixture
def torch():
    pytest.importorskip("sklearn")
    return pytest.importorskip("torch")


def test_plan(torch):
    from sensors34 import jobs, SEEDS

    for version, count in [("03", 9), ("04", 24)]:
        a, b = jobs(version)
        assert len(set(a + b)) == len(a + b) == count
    assert {x[2] for x in a + b if x[0] == "detection"} == set(SEEDS)
    assert {x[2] for x in a + b if x[1] == "moco"} == set(SEEDS)


def test_detector(torch):
    from sensors34.detection import ap50

    rows = [["a", [[1, 0, 0, 10, 10]]], ["b", [[1, 0, 0, 10, 10]]]]
    pred = [[0, 1, 0.9, 0, 0, 10, 10], [1, 1, 0.8, 0, 0, 10, 10]]
    assert ap50(rows, pred)["AP50"] == 1
    assert ap50(rows, [])["AP50"] == 0
    assert ap50(rows, [pred[0], pred[0]])["AP50"] < 0.51


def test_weighted_router(torch):
    from sensors34.report import evaluate

    y = torch.arange(24) % 2
    saved = {str(i): {k: torch.randn(24, 2) for k in ("test", "validation")} for i in range(4)}
    result = evaluate("sar", saved, y, y, None)
    assert 1 <= len(result["weights"]) == len(result["order"]) <= 3
    for row in saved.values():
        row["test"] *= -1
    other = evaluate("sar", saved, y, 1 - y, None)
    assert all(result[k] == other[k] for k in ("order", "weights", "threshold"))


def test_resume_and_weights(tmp_path, torch, monkeypatch):
    import sensors34 as s
    from sensors34.report import summarize
    from openaerialai.tracks.prepare import _save
    from hl.data import load, write

    bank = tmp_path / "bank"
    out = tmp_path / "out"
    out.mkdir()
    info = {}
    for task, shape in (("hyper", (103,)), ("lidar", (3, 32)), ("pan", (1, 32, 32))):
        folder = bank / task
        folder.mkdir(parents=True)
        files = {
            k: _save(folder, k, torch.randn(12, *shape), torch.arange(12) % 2)
            for k in ("train", "validation", "test")
        }
        info[task] = dict(labels=["a", "b"], files=files)
    write(bank / "ready.json", dict(tasks=info))
    cfg = s.config
    monkeypatch.setattr(s, "config", lambda *args: dict(cfg(*args), epochs=1, batch=4))
    orig = s.train

    def stop(*args, **kwargs):
        (tmp_path / "stop").touch()
        return orig(*args, **kwargs)

    def run(i):
        s.execute("03", bank, None, None, out, {}, i, torch.device("cpu"), float("inf"))

    monkeypatch.setenv("HL_PAUSE", str(tmp_path / "stop"))
    with monkeypatch.context() as m:
        m.setattr(s, "train", stop)
        run(0)
    assert (out / "42/hyper/mlp/resume.pt").exists()
    (tmp_path / "stop").unlink()
    run(0)
    run(1)
    run(0)
    summarize("03", bank, None, None, out, {})
    assert len(load(out / "weights.json")) == 9
    assert len(load(out / "summary.json")) == 3
    (out / "42/hyper/mlp/best.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        run(0)
