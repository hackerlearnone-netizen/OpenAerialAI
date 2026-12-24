import ast
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import burn_tpu as b
import pytest
import torch
from burn_tpu import worker as w

ROOT = Path(__file__).resolve().parents[1]


def test_sources():
    hashes = set()
    for stage in ("prepare", "queue"):
        cells = json.loads(
            (ROOT / f"notebooks/kaggle_burn_tpu_{stage}.ipynb").read_bytes()
        )["cells"]
        assert not any(c.get("outputs") for c in cells)
        settings = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse("".join(cells[1]["source"])).body
        }
        assert not settings["PRIVATE_AND_REVIEWED"]
        code = "".join(cells[-1]["source"])
        compile(code, stage, "exec")
        (payload,) = [
            n.value
            for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and n.value.startswith("UEsDB")
        ]
        raw = base64.b64decode(payload)
        sha = hashlib.sha256(raw).hexdigest()
        assert sha in code
        hashes.add(sha)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert all(k.endswith(".py") for k in z.namelist())
            for name in [
                "burn_tpu/worker.py",
                "burn_tpu/__init__.py",
                "flagship/geobench.py",
            ]:
                assert z.read(name).decode() == (ROOT / "experiments" / name).read_text(
                    encoding="utf8"
                )
    assert len(hashes) == 1


def test_metric():
    pred = torch.tensor([0, 0, 1, 1, 1])
    y = torch.tensor([0, 1, 1, 1, 2])
    cm = w.confusion(pred, y)
    assert cm.tolist() == [[1, 0], [1, 2]]
    assert w.miou(cm) == pytest.approx((0.5 + 2 / 3) / 2)
    x = torch.randn(1, 2, 1, 5, requires_grad=True)
    w.loss(x, y.reshape(1, 1, 5)).backward()
    assert torch.isfinite(x.grad).all() and x.grad[..., 4].abs().sum() == 0


def test_champions_separate():
    state = {"mode": "champions", "done": {}, "source": "a"}
    assert b.pending(state) == ["champions03-137", "champions03-2026"]
    for job in b.pending(state):
        state["done"][job] = {"test_miou": 0.8}
    assert b.summary(state)["score"] == 0.8
    assert "selection" not in state


def test_resume_reject_wrong_source(tmp_path):
    prior = tmp_path / "prior"
    state = b.restore(prior, {"mode": "full"}, None)
    state["active"] = ["hpo-00"]
    b.write(prior / b.STATE, state)
    folder = prior / "hpo-00"
    folder.mkdir()
    (folder / "resume.pt").write_bytes(b"test")
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        b.restore(out, {"mode": "champions"}, prior)
    assert b.restore(out, {"mode": "full"}, prior)["part"] == 2
    assert (out / "hpo-00/resume.pt").read_bytes() == b"test"


def test_all_versions(tmp_path, monkeypatch):
    import importlib.metadata

    source = "test"
    data = tmp_path / "input"
    data.mkdir()
    (data / b.ARCHIVE).write_bytes(b"images")
    (data / "encoder").write_bytes(b"base")
    b.write(
        data / b.DATA,
        {
            "source": source,
            "archive": b.sha(data / b.ARCHIVE),
            "base": b.sha(data / "encoder"),
            "file": "encoder",
        },
    )
    fake = SimpleNamespace(
        search_plan=lambda: list(range(16)), REPEAT_SEEDS=(205, 913, 1829, 2007, 2254)
    )
    monkeypatch.setitem(sys.modules, "flagship.geobench", fake)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "test")
    monkeypatch.setattr(b, "INPUT", data)
    monkeypatch.setattr(b, "chips", lambda: [0, 1])
    monkeypatch.setattr(
        b.shutil, "disk_usage", lambda p: SimpleNamespace(free=30 * b.GIB)
    )
    jobs = []

    class Child:
        returncode = 0

        def __init__(self, cmd, env):
            out = Path(cmd[-3])
            job = cmd[-2]
            assert env["TPU_PROCESS_BOUNDS"] == "1,1,1"
            assert job not in jobs
            if job.startswith("seed"):
                assert (
                    b.read(out / b.STATE)["selection"] == "hpo-05" and len(jobs) >= 16
                )
                row = {"test_miou": 0.75}
            else:
                row = {"validation_miou": 0.9 if job == "hpo-05" else 0.5}
            jobs.append(job)
            (out / job).mkdir()
            b.write(out / job / "result.json", dict(row, weights={}))

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(b.subprocess, "Popen", Child)
    for i in range(7):
        work = tmp_path / f"work{i}"
        monkeypatch.setattr(b, "WORK", work)
        b.queue(source, "full", 10, 2, i > 0)
        out = work / "burn-tpu-full"
        active = b.read(out / b.STATE)
        assert active["part"] == i + 1
        b.write(data / b.STATE, active)
    assert len(jobs) == 21 and b.read(out / "summary.json")["score"] == 0.75
    assert b.environment(0)["TPU_PROCESS_PORT"] != b.environment(1)["TPU_PROCESS_PORT"]


def test_checkpoint_training(tmp_path, monkeypatch):
    if sys.platform == "win32":
        monkeypatch.setitem(
            sys.modules, "fcntl", SimpleNamespace(LOCK_EX=2, flock=lambda *args: None)
        )
    fake = SimpleNamespace(EPOCHS=2, PATIENCE=10, PHYSICAL_BATCH=4)
    monkeypatch.setitem(sys.modules, "flagship.geobench", fake)
    monkeypatch.setattr(w, "evaluate", lambda *args: 0.8)

    class Net(torch.nn.Conv2d):
        def forward(self, x):
            return SimpleNamespace(output=super().forward(x))

    net = Net(1, 2, 1)
    data = [
        {
            "image": torch.ones(4, 1, 224, 224),
            "mask": torch.zeros(4, 224, 224, dtype=torch.long),
        }
    ] * 4
    dm = SimpleNamespace(
        train_dataloader=lambda: data,
        train_augmentations=lambda x: x,
        val_dataloader=list,
    )
    args = (net, dm, {"lr": 0.001, "batch_size": 8}, 0, tmp_path, torch.device("cpu"))
    checks = iter([False, True])
    xm = SimpleNamespace(mark_step=lambda: None)
    assert w.fit(*args, lambda: next(checks), xm) is None
    assert torch.load(tmp_path / "resume.pt", weights_only=True)["offset"] == 2
    result = w.fit(*args, lambda: False, xm)
    assert result["history"] == [0.8, 0.8]
    assert set(result["weights"]) == {"best.pt", "last.pt"}
