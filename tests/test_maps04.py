import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_notebook_pair():
    from build_dg import build

    hashes = set()
    for train, mode in [(True, "queue"), (False, "prepare")]:
        nb = json.loads((ROOT / f"notebooks/maps04_{mode}.ipynb").read_text(encoding="utf8"))
        assert nb == build(train, maps04=True)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        assert "from maps04 import run" in code
        hashes.add(next(l for l in code.splitlines() if l.startswith("SOURCE_SHA=")))
        if train:
            assert env["GPU"] == ("L4", "A100") and env["MINUTES"] == 90
            assert env["RUN_ID"] == "maps04" and "HL_PAUSE" in code and "runtime.unassign()" in code
        else:
            assert "prepare-maps04" in code
    assert len(hashes) == 1


@pytest.fixture
def m():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import maps04

    return maps04


def test_record(m):
    prior = m.load(ROOT / "results/maps01_summary.json")
    d = m.load(ROOT / "results/maps23_summary.json")
    assert {k: d[k]["fit"]["sha"] for k in ("drone", "land")} == m.PARENTS
    assert d["burn"]["fit"]["epoch"] == 0
    for k, r in d.items():
        assert r["fit"]["config"]["parent"] == prior[k]["fit"]["sha"]
        metric = "mAP" if k == "drone" else "mean_iou"
        assert r["delta"][metric] == pytest.approx(r["test"][metric] - prior[k]["test"][metric])
        assert r["fit"]["score"] == max([r["fit"]["initial"]] + [row[1] for row in r["fit"]["history"]])


def test_focus(m):
    rows = [["a", [[6, 0, 0, 10, 10]], []], ["b", [[1, 0, 0, 4, 6]], []], ["c", [[1, 0, 0, 33, 33]], []]]
    assert m.data.focus(rows, [0, 5, 0]) == dict(trucks=[0], small=[1], roads=[1])


def test_resume_and_verify(m, tmp_path):
    seen = []

    def stage(task, folder):
        if seen == ["drone"]:
            seen.append("pause")
            raise m.Pause()
        seen.append(task)
        path = folder / "best.safetensors"
        path.write_bytes(task.encode())
        return dict(fit=dict(sha=m.digest(path), history=[]))

    with pytest.raises(m.Pause):
        m.execute(tmp_path, float("inf"), stage)
    m.execute(tmp_path, float("inf"), stage)
    assert seen == ["drone", "pause", "land"]
    (tmp_path / "land/best.safetensors").write_bytes(b"")
    with pytest.raises(ValueError):
        m.execute(tmp_path, float("inf"), stage)


def test_segmentation_resume(m, tmp_path, monkeypatch):
    from maps04 import runner

    t = m.torch

    class Auto:
        report = {}

        def select(self, *args):
            pass

        def backward(self, model, x, y, ids, loss, dense):
            value = loss(model(x), y)
            value.backward()
            return value.detach()

    class Net(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = t.nn.Conv2d(3, 5, 1)

        def forward(self, x):
            return self.encoder(x)

    data = dict(train=(t.randn(4, 3, 8, 8), t.randint(0, 5, (4, 8, 8))))
    data["validation"] = data["train"]

    def fit():
        t.manual_seed(123)
        return runner.fit(
            Net(), data, list("abcde"), "land", tmp_path, Auto(), float("inf"), {"roads": [0]}
        )

    original = runner.segment

    def pause(*args):
        if (tmp_path / "epoch-01.json").exists():
            raise m.Pause()
        return original(*args)

    with monkeypatch.context() as ctx:
        ctx.setattr(runner, "segment", pause)
        with pytest.raises(m.Pause):
            fit()
    assert (tmp_path / "resume.pt").exists()
    result = fit()
    assert len(result["history"]) == len(list(tmp_path.glob("epoch*.safetensors"))) == 6


def test_cached_check(m, tmp_path, monkeypatch):
    path = tmp_path / "images.bin"
    path.write_bytes(b"good")
    sha = m.digest(path)
    m.data.verify_file(path, sha, tmp_path)
    with monkeypatch.context() as ctx:
        ctx.setattr(m.data, "digest", lambda p: pytest.fail("repeat read"))
        m.data.verify_file(path, sha, tmp_path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        m.data.verify_file(path, sha, tmp_path)


def test_device_change(m, tmp_path, monkeypatch):
    bank = tmp_path / "maps04-v1/data"
    run = tmp_path / "maps23-v1/runs/maps23"
    bank.mkdir(parents=True)
    run.mkdir(parents=True)
    prior = run / "summary.json"
    m.write(prior, m.load(ROOT / "results/maps23_summary.json"))
    m.write(bank / "ready.json", dict(source="new", parents=m.PARENTS, baseline=m.digest(prior)))
    monkeypatch.setattr(m.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(m, "execute", lambda *args: None)
    for name in ("NVIDIA L4", "NVIDIA A100-SXM4-40GB"):
        monkeypatch.setattr(m.torch.cuda, "get_device_name", lambda i: name)
        m.run("maps04", tmp_path, tmp_path, float("inf"), "new")
    assert len(m.load(bank.parent / "runs/maps04/sessions.json")) == 2
    m.write(prior, {})
    with pytest.raises(ValueError, match="changed"):
        m.run("maps04", tmp_path, tmp_path, float("inf"), "new")
