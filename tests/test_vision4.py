import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_pair():
    from build_kaggle_vision4 import build

    hashes = set()
    for flag, mode in [(False, "prepare"), (True, "queue")]:
        nb = json.loads((ROOT / f"notebooks/kaggle_vision4_{mode}.ipynb").read_text())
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
    import vision4

    return vision4


def test_unique_scenes(v):
    from collections import Counter
    from vision4.data import unique_scenes

    a = [(i, i, str(i)) for i in range(100)]
    b = [(i, i, str(i)) for i in range(99, 199)]
    rows = list(unique_scenes([a + [a[0]], b]))
    assert len(rows) == len({r[0] for r in rows}) == 198
    assert all(r[0] != 99 for r in rows)
    for label in [0, 1]:
        assert Counter(r[2] for r in rows if r[1] == label) == {0: 59, 1: 20, 2: 20}
    with pytest.raises(ValueError, match="Too few"):
        list(unique_scenes([a[:40]]))


def test_ranking(v):
    import torch as t
    from vision4.retrieval import evaluate

    z = t.eye(2).repeat(2, 1)
    q = t.tensor([0, 1])
    report, index = evaluate(z, t.tensor([0, 1, 0, 1]), q, q + 2)
    assert report["rank1"] == report["mAP"] == 1
    assert index["top20"][:, 0].tolist() == [2, 3]
    with pytest.raises(ValueError, match="leakage"):
        evaluate(z, q, q, q)


def test_splits(v):
    from vision4.data import partition, sample_tracks

    assert partition("M0203", True) == "validation"
    assert partition("M0201", False) is None
    assert partition("M1301", True) == "test"
    assert partition("M0301", False) == "train"
    tracks = sample_tracks({1: [[i, i] for i in range(30)], 2: [[i, i] for i in range(10)]})
    assert len(tracks) == 1 and min(t for t, _ in tracks[0][1:]) >= 20


def test_identity(v):
    from vision4.tracking import identity

    a, b = [0, 0, 10, 10], [20, 20, 10, 10]
    events = [{"gt": [[1, *a], [2, *b]]}] * 2
    tracks = [dict(ids=[1, 2], xywh=[a, b]) for _ in range(2)]
    assert identity(events, tracks) == (4, 4, 4)
    tracks[1]["ids"] = [2, 1]
    assert identity(events, tracks) == (2, 4, 4)


def test_queue(v, tmp_path, monkeypatch):
    import torch as t
    from hl import checkpoint
    from hl.data import load, write
    from sensors02.training import atomic
    from vision4 import queue, retrieval

    out = tmp_path / "run"
    out.mkdir()

    class Tiny(t.nn.Module):
        def __init__(self, bank, kind, n):
            super().__init__()
            self.proj = t.nn.Linear(3, 8)
            self.head = t.nn.Linear(8, n, bias=False)

        def forward(self, x):
            return t.nn.functional.normalize(self.proj(x.float().mean((2, 3)) / 255), dim=1)

    monkeypatch.setattr(retrieval, "Encoder", Tiny)
    parts = ["train", "validation", "test"]
    write(tmp_path / "ready.json", dict(splits={k: [f"M000{i}"] for i, k in enumerate(parts)}))
    for k in ["M0000", "M0001", "M0002"]:
        rows = []
        for i in range(4):
            gt = [[1, 0, 0, 10, 10], [2, 20, 20, 10, 10]]
            rows.append(
                dict(
                    frame=i * 24,
                    gt=gt,
                    detections=[[i * 2, 1, 0, 0, 10, 10], [i * 2 + 1, 2, 20, 20, 10, 10]],
                )
            )
        write(
            tmp_path / (k + ".json"),
            dict(events=rows, tracks=[[[24 * i, i * 2 + j] for i in range(4)] for j in range(2)]),
        )
        atomic(dict(x=t.randint(256, (8, 3, 8, 8))), tmp_path / (k + ".safetensors"))
    atomic(
        dict(
            x=t.randint(256, (120, 3, 8, 8)),
            y=t.arange(2).repeat_interleave(20).repeat(3),
            split=t.arange(3).repeat_interleave(40),
        ),
        tmp_path / "search.safetensors",
    )
    write(tmp_path / "search.json", dict(names=list(map(str, range(120)))))

    def run(i):
        queue.execute(tmp_path, out, i, t.device("cpu"), float("inf"))

    calls = 0

    def halt(deadline):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise checkpoint.Pause()

    with monkeypatch.context() as m:
        m.setattr(checkpoint, "check", halt)
        run(0)
    assert t.load(next(out.rglob("resume.pt")), weights_only=True)["offset"] == 8
    run(0)
    run(1)
    queue.summarize(out)
    assert len(load(out / "weights.json")) == 63
    assert len(list(out.rglob("tracks.json"))) == 3
    assert len(list(out.rglob("index.safetensors"))) == 6
    monkeypatch.setattr(queue, "trial", lambda *a: pytest.fail("retrained"))
    run(0)
    next(out.rglob("best.safetensors")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed weights"):
        queue.summarize(out)
