import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_pair():
    from build_kaggle_vision59 import build

    hashes = set()
    for flag, mode in [(False, "prepare"), (True, "queue")]:
        nb = json.loads((ROOT / f"notebooks/kaggle_vision59_{mode}.ipynb").read_text())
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
    import vision59

    return vision59


def test_vehi_identity_and_camera_parser(v, tmp_path):
    from vision59.data import veri_groups

    for name in ["0001_c001_a.jpg", "0001_c002_b.jpg", "0002_c001_c.jpg", "junk.jpg"]:
        (tmp_path / name).touch()
    groups = veri_groups(tmp_path)
    assert list(groups) == [1] and set(groups[1]) == {1, 2}


def test_thermal_resume(v, tmp_path, monkeypatch):
    import torch as t
    from hl.data import load
    from vision59 import external
    from vision59.data import save

    class Fake(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.transform = t.nn.Identity()

        def forward(self, x):
            return [
                dict(labels=t.tensor([1]), scores=t.tensor([0.9]), boxes=t.tensor([[0, 0, 4, 4]]))
                for _ in x
            ]

    monkeypatch.setattr(external, "detector", lambda bank: Fake())
    monkeypatch.setattr(
        external,
        "load_file",
        lambda path: dict(x=t.zeros(51, 1, 8, 8)) if path.endswith("thermal.safetensors") else {},
    )
    save(
        tmp_path,
        "thermal",
        dict(x=t.zeros(51, 1, 8, 8)),
        [[str(i), [[1, 0, 0, 4, 4]]] for i in range(51)],
    )

    def run():
        external.external(tmp_path, tmp_path, tmp_path, "thermal", "42", t.device("cpu"), float("inf"))

    run()
    assert load(tmp_path / "result.json")["test"]["AP50"] == 1
    monkeypatch.setattr(external.detection, "evaluate", lambda *a: pytest.fail("repeated block"))
    run()
    assert load(tmp_path / "detections.json")["rows"][-1][0] == 50


def test_reports():
    for name, n, epochs in [("vision4", 9, 6), ("sensors09", 3, 3)]:
        data = json.loads((ROOT / f"results/{name}_summary.json").read_text())
        assert sum(r["done"] for r in data["lanes"] if r["complete"]) == n
        assert len(data["weights"]) == n * (epochs + 1)
        for path, sha in data["weights"].items():
            assert len(sha) == 64
            if path.endswith("best.safetensors"):
                for i in range(1, epochs + 1):
                    assert path.replace("best", f"epoch-{i:02d}") in data["weights"]


def test_camera_split(v, tmp_path):
    import torch
    from vision59.data import save
    from vision59.runner import samples

    rows = dict(
        x=torch.zeros(6, 3, 16, 16),
        y=torch.tensor([0, 0, 0, 1, 1, 1]),
        camera=torch.tensor([1, 2, 3, 3, 2, 1]),
    )
    save(tmp_path, "reid-test", rows, [])
    x, y, q, g = samples(tmp_path, "reid", "test")
    assert q.tolist() == [0, 3] and g.tolist() == [1, 2, 4, 5]
    rows["camera"][1] = 1
    save(tmp_path, "reid-test", rows, [])
    with pytest.raises(ValueError, match="Camera leakage"):
        samples(tmp_path, "reid", "test")


def test_association(v):
    import numpy as np
    import torch
    from vision59.association import audit, link

    class High(torch.nn.Module):
        def forward(self, x):
            return torch.full((*x.shape[:-1], 1), 12.0)

    events = [
        dict(frame=i * 3, gt=[[1, 0, 0, 10, 10]], detections=[] if i == 1 else [[i, -1, 0, 0, 10, 10]])
        for i in range(3)
    ]
    for kind, count in [("motion", 1), ("velocity", 0), ("memory", 0)]:
        rows = link(High(), events, np.ones((3, 128), np.float32), kind, float("inf"))
        totals, ids = audit(events, rows)
        assert ids == [1, 1] and totals[3:5] == [count, 1]


def test_pipeline(v):
    import torch
    from vision59.external import process

    class Detector:
        def __call__(self, x):
            return [
                dict(
                    labels=torch.tensor([3, 1]),
                    scores=torch.tensor([0.9, 0.99]),
                    boxes=torch.tensor([[0, 0, 10, 10], [5, 5, 10, 10]]),
                )
                for _ in x
            ]

    class Embed(torch.nn.Module):
        def forward(self, x):
            return torch.ones(len(x), 128)

    rows = [dict(frame=i * 21, gt=[[9, 0, 0, 10, 10]]) for i in range(3)]
    from vision4.tracking import network

    r, z = process(
        torch.zeros(3, 3, 16, 16),
        rows,
        Detector(),
        {3},
        Embed(),
        network("motion"),
        "motion",
        torch.device("cpu"),
        float("inf"),
    )
    assert z.shape == (3, 128) and r["queries"][0]["rank1"]
    assert len(r["tracks"]) == 3 and r["totals"][2] == 3


def test_resume(v, tmp_path, monkeypatch):
    import torch as t
    from hl import checkpoint
    from hl.data import load, write
    from vision4 import retrieval
    from vision59 import queue
    from vision59.data import save

    class Tiny(t.nn.Module):
        def __init__(self, bank, kind, n):
            super().__init__()
            self.proj = t.nn.Linear(3, 8)
            self.head = t.nn.Linear(8, n, bias=False)

        def forward(self, x):
            return t.nn.functional.normalize(self.proj(x.float().mean((2, 3)) / 255), dim=1)

    monkeypatch.setattr(retrieval, "Encoder", Tiny)
    assert len(set(sum(queue.LANES, ()))) == 13
    monkeypatch.setattr(queue, "LANES", ((("search", "avg"),), (("reid", "dual"),)))
    write(tmp_path / "ready.json", dict(splits={}))
    out = tmp_path / "out"
    out.mkdir()
    for task in ["search", "reid"]:
        for part in ["train", "validation", "test"]:
            save(
                tmp_path,
                task + "-" + part,
                dict(x=t.rand(40, 3, 8, 8), y=t.arange(10).repeat_interleave(4), camera=t.arange(40)),
                [],
            )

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
    assert len(load(out / "weights.json")) == 14
    monkeypatch.setattr(queue, "trial", lambda *a: pytest.fail("retrained"))
    run(0)
    next(out.rglob("best.safetensors")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed weights"):
        queue.summarize(out)
