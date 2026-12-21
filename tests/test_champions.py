import sys, json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_colab():
    from build_dg import build

    hashes = set()
    for train in (False, True):
        name = "queue" if train else "prepare"
        nb = json.loads((ROOT / "notebooks" / f"champions_{name}.ipynb").read_text())
        assert nb == build(train, champions=True)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        hashes.add(next(s for s in code.splitlines() if s.startswith("SOURCE_SHA=")))
        assert "from champions import run" in code and "smart-budget" not in code
        assert "run_logged([python" in code and "HL_PAUSE" in code
        if train:
            assert env["RUN_ID"] == "champions01" and env["MINUTES"] == 90
            assert env["GPU"] == ("L4", "A100", "G4") and "champions-v1/data/ready.json" in code
        else:
            assert env["GPU"] == "CPU" and 'run_dir = root/"champions-v1"/"data"' in code
    assert len(hashes) == 1


def test_routing():
    t = pytest.importorskip("torch")
    from champions.router import choose, apply, validate

    y = t.tensor([0, 1] * 80)
    a = t.tensor([[0.99, 0.01], [0.55, 0.45]] * 80)
    b = t.tensor([[0.49, 0.51], [0.01, 0.99]] * 80)
    original = a.clone()
    preds = {"a": a, "b": b}
    policy = choose(preds, y, float("inf"))
    p, calls = apply(preds, policy["order"], policy["thresholds"])
    assert p.argmax(1).equal(y) and calls == [160, 80] and a.equal(original)
    assert len(choose({"a": a, "copy": a}, y, float("inf"))["order"]) == 1
    with pytest.raises(ValueError):
        validate(a * 2, 160, 2)


def test_cpu_to_champions(tmp_path, monkeypatch):
    t = pytest.importorskip("torch")
    from safetensors.torch import save_file
    import champions as c
    import champions.data as d
    from hl.data import write, load
    from openaerialai.tracks.prepare import digest

    root = tmp_path
    arena = root / "arena-v1"
    smart = arena / "smart-runs" / "smart02"
    bank = root / "bank"
    out = root / "out"
    out.mkdir()
    smart.mkdir(parents=True)
    identity = dict(source=d.G4_SOURCE, inputs={})
    write(arena / "ready.json", identity)
    write(smart / "identity.json", identity)
    write(smart / "progress.json", dict(complete=True))
    labels = ["a", "b"]
    y = t.tensor([0, 1] * 30)
    pred = t.tensor([[0.9, 0.1], [0.1, 0.9]] * 30)
    dataset = {k: (t.ones(len(y), 3), y) for k in ("train", "validation", "test")}
    monkeypatch.setattr(d.smart, "ORDER", ["aid", "land"])
    monkeypatch.setattr(d, "encoder", lambda *args: (None, 1))
    monkeypatch.setattr(d, "dataset", lambda *args: (dataset, labels))
    for panel in d.smart.ORDER:
        for m in ("full", "lora"):
            path = smart / f"{panel}-{m}-42"
            dest = path / "large"
            dest.mkdir(parents=True)
            save_file(dict(validation=pred, test=pred.clone()), str(dest / "pred.safetensors"))
            write(path / "final_router.json", dict(test=dict(accuracy=1.0)))
            write(
                path / "summary.json",
                dict(
                    large=dict(
                        trainable=25,
                        fit=dict(score=0.1 if m == "lora" else 0.2),
                        counts={k: len(y) for k in dataset},
                        labels=labels,
                        test=dict(accuracy=1.0, mean_iou=0.4),
                    )
                ),
            )
    d.prepare(root, bank, root / "local", float("inf"), "snapshot")
    panels = load(bank / "ready.json")["panels"]
    calls = []

    def trial(key, dest, data, item, seed):
        assert key == "large-lora"
        calls.append(seed)
        if len(calls) == 2:
            raise c.Pause()
        save_file(dict(test=pred), str(dest / "pred.safetensors"))
        f = dest / "best.safetensors"
        save_file(dict(x=pred), str(f))
        return dict(test=dict(accuracy=1.0, mean_iou=0.4), fit=dict(sha=digest(f)))

    args = bank, out, panels, float("inf"), lambda *a: dataset, trial
    with pytest.raises(c.Pause):
        c.execute(*args)
    c.execute(*args)
    c.execute(*args)
    assert calls == [137, 137, 137, 2026, 2026]
    assert len(list(out.glob("*/*/best.safetensors"))) == 4
    assert len(load(out / "weights.json")) == 4
    assert load(out / "progress.json")["complete"]
    assert all(len(row["seeds"]) == 3 for row in load(out / "summary.json"))


def test_kaggle_pair():
    from build_kaggle_sensors import kaggle
    from kaggle_sensors import partition

    experts = {task: ("x", "y", "z") for task in ("sar", "thermal", "temporal")}
    a, b = (partition(experts, i) for i in (0, 1))
    for task, keys in experts.items():
        assert set(a[task]).isdisjoint(b[task]) and set(a[task] + b[task]) == set(keys)
    for train in (False, True):
        name = "queue" if train else "prepare"
        nb = kaggle(train)
        assert nb == json.loads((ROOT / "notebooks" / f"kaggle_sensors_{name}.ipynb").read_text())
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        assert "google.colab" not in code and "CUDA_VISIBLE_DEVICES" in code
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
