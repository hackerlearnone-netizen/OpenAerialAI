import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "experiments"))


@pytest.mark.parametrize("train,name", [(True, "queue"), (False, "prepare")])
def test_snapshot(train, name):
    from build_dg import build

    nb = json.loads((ROOT / "notebooks" / f"arena_{name}.ipynb").read_text())
    assert nb == build(train, arena=True)
    settings, code = ["".join(cell["source"]) for cell in nb["cells"][1:]]
    env = {}
    exec(settings, env)
    with pytest.raises(PermissionError):
        exec(code, env)
    assert "from arena import run" in code and "--seed" in code
    if train:
        assert env["GPU"] == ("L4", "A100", "G4") and env["MINUTES"] == 90
        assert "HL_PAUSE" in code and "arena-v1/ready.json" in code
        assert env["PROFILE"] == "smart" and "profile=PROFILE" in code
        assert "settle_budget(*reservation" in code and "smart-budget.json" in code
        assert code.index("token, deadline = reserve_budget") < code.index("versions = {n:")


@pytest.fixture
def torch():
    t = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("sklearn")
    t.set_num_threads(1)
    return t


def test_protocol(torch):
    import arena

    screen = list(arena.plan("screen"))
    assert len(screen) == 12
    all_jobs = list(arena.plan("all"))
    assert len(all_jobs) == len(set(job[0] for job in all_jobs)) == 108
    assert screen == all_jobs[:12]
    assert set(arena.S2).isdisjoint(arena.HLS)
    assert len(arena.RGB) == 18


@pytest.mark.parametrize("method", ["frozen", "lora", "full"])
def test_resume_queue(torch, method, monkeypatch, tmp_path):
    import arena
    from arena.trial import fit
    from torch import nn

    monkeypatch.setattr(
        arena, "plan", lambda _: iter([("tiny-" + method + "-42", "tiny", method, 42, ("a", "b", "c"))])
    )
    data = {k: (torch.rand(20, 3), torch.arange(20) % 2) for k in ("train", "validation", "test")}
    calls = []

    def trial(key, path, data, labels, task, m, s):
        calls.append(key)
        if len(calls) == 2:
            raise arena.Pause()
        net = nn.Sequential()
        net.add_module("qkv", nn.Linear(3, 5))
        return fit(net, 5, data, task, labels, m, s, path, float("inf"), 1.0)

    def run():
        arena.execute(tmp_path, "screen", float("inf"), lambda task: (data, ["x", "y"]), trial)

    with pytest.raises(arena.Pause):
        run()
    run()
    run()
    assert calls == ["a", "b", "b", "c"]
    assert len(list(tmp_path.glob("*/*/best.safetensors"))) == 3
    rows = arena.load(tmp_path / "screen.json")
    assert "simulated routing" in (tmp_path / "screen.csv").read_text()
    assert len(rows) == 4 and any(r["model"] == "OpenAerialAI" for r in rows)
    assert all(0 <= r["metrics"]["accuracy"]["mean"] <= 1 for r in rows)


def test_multilabel(torch, tmp_path):
    from arena.trial import fit

    data = {
        k: (torch.rand(12, 3), torch.randint(0, 2, (12, 2))) for k in ("train", "validation", "test")
    }
    result = fit(
        torch.nn.Linear(3, 4), 4, data, "benv2", ["a", "b"], "frozen", 42, tmp_path, float("inf"), 1
    )
    assert 0 <= result["test"]["macro_ap"] <= 1


def test_masks(torch, tmp_path):
    from arena.trial import fit
    from torch import nn

    class Fake(nn.Module):
        def __init__(self):
            super().__init__()
            self.mean = 0
            self.std = 1

        def encoder(self, x):
            return [torch.rand(len(x), 5, 8)]

    data = {
        k: (torch.rand(2, 6, 224, 224), torch.randint(0, 2, (2, 224, 224)))
        for k in ("train", "validation", "test")
    }
    result = fit(Fake(), 8, data, "burn", ["a", "b"], "frozen", 42, tmp_path, float("inf"), 1)
    assert 0 <= result["test"]["mean_iou"] <= 1
