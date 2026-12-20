import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "experiments"))


def test_shared_limit_cross_gpu_and_interruption(tmp_path):
    from arena_budget import reserve_budget, settle_budget

    path = tmp_path / "smart-budget.json"
    token, end = reserve_budget(path, "run", "L4", 3, 10, 90, 20)
    assert end == 5410
    settle_budget(path, token, 1140)
    assert json.loads(path.read_text())[0]["cu"] == 1
    for _ in range(5):
        reserve_budget(path, "run", "A100", 10, 10, 90, 20)
    token, end = reserve_budget(path, "other", "A100", 10, 10, 90, 20)
    assert end == 1450
    with pytest.raises(RuntimeError):
        reserve_budget(path, "other", "L4", 3, 10, 90, 20)
    assert sum(e["cu"] for e in json.loads(path.read_text())) == 80


def test_smart_promotion(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("sklearn")
    import arena
    from arena import smart

    results = {}
    n = 0
    for name, task, method, seed, keys in smart.plan(tmp_path, results, arena.PANELS):
        n += len(keys)
        if task == "resisc45":
            if method == "lora":
                assert keys == ("geo", "large", "base")
            elif method == "full":
                assert keys == ("base",)
        # First seed favors small. Repeats reverse that order. LoRA favors base.
        results[name] = {
            k: dict(
                fit=dict(score=i if method == "frozen" and seed == 42 else 10 - i),
                test=dict(accuracy=0.99 if k == "small" else 0.1),
            )
            for i, k in enumerate(keys)
        }
    assert len(results) == 60 and n == 172
    assert len(json.loads((tmp_path / "promotions.json").read_text())) == 60


def test_smart_complete_and_resume(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("sklearn")
    import arena
    from safetensors.torch import save_file

    monkeypatch.setattr(arena.smart, "ORDER", ("resisc45",))
    calls = []

    def trial(key, dest, data, labels, task, method, seed):
        calls.append((key, method, seed))
        if len(calls) == 10:
            raise arena.Pause()
        p = torch.tensor([[0.75, 0.25], [0.1, 0.9]])
        save_file({"validation": p, "test": p.clone()}, str(dest / "pred.safetensors"))
        return dict(
            fit=dict(
                score=float(arena.smart.RGB.index(key)) + {"full": 0, "lora": 1, "frozen": 2}[method]
            ),
            test=dict(accuracy=1.0),
        )

    def data(task):
        return {k: (None, torch.arange(2)) for k in ("validation", "test")}, ["a", "b"]

    def run():
        arena.execute(tmp_path, "smart", float("inf"), data, trial)

    with pytest.raises(arena.Pause):
        run()
    run()
    run()
    assert len(calls) == 20 and len(set(calls)) == 19
    result = arena.load(tmp_path / "resisc45-full-42" / "final_router.json")
    assert "small-full" in result["order"]
    assert arena.load(tmp_path / "progress.json")["complete"]
