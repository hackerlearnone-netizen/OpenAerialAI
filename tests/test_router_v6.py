import numpy as np
import pytest

from tools.router_v6 import PROTOCOLS, derive_ndvi, run


def stream(task, ids):
    shape = {"multi": (10, 25), "breizh": (1, 46), "thermal": (1, 256, 320)}[task]
    return dict(x=np.ones((len(ids), *shape), np.float32), channels=PROTOCOLS[task][2],
                ids=ids, source="HIT-UAV" if task == "thermal" else "BreizhCrops")


def scores(classes):
    return np.eye(7)[classes]


def test_parallel_alignment_and_disagreement():
    a = stream("multi", ["a", "b", "c"])
    b = stream("breizh", ["b", "a", "d"])

    def predict(ref, x):
        return scores([0, 1, 2] if "/multi/" in ref else [1, 2, 0])

    serial = run([a, b], predict, fuse=True)
    assert serial == run([a, b], predict, fuse=True, workers=2)
    rows = serial["fusion"]["rows"]
    assert set(rows) == {"a", "b"}
    assert rows["b"]["label"] == "1"
    assert rows["a"]["reason"] == "family_disagreement"
    assert rows["a"]["label"] is None


def test_escalation_only_for_uncertain_rows():
    calls = []

    def predict(ref, x):
        calls.append(len(x))
        return np.array([[1, 0, 0, 0, 0, 0, 0], [1 / 7] * 7]) if len(x) == 2 else np.full((1, 7), 1 / 7)

    result = run([stream("multi", ["a", "b"])], predict)
    assert calls == [2, 1, 1]
    rows = result["families"]["multi"]["rows"]
    assert rows["a"]["accepted"] and not rows["b"]["accepted"]
    assert len(rows["b"]["experts"]) == 3


def test_derive_and_limit():
    pytest.importorskip("torch")
    a = stream("multi", ["a"])
    a["x"][:, 2] = 0.25
    a["x"][:, 6] = 0.75
    assert np.allclose(derive_ndvi(a["x"]), 0.5)
    result = run([a], lambda ref, x: np.full((1, 7), 1 / 7), derive=True, fuse=True, limit=1)
    assert result["fusion"]["rows"]["a"]["reason"] == "low_confidence"
    assert all(len(g["rows"]["a"]["experts"]) == 1 for g in result["families"].values())


def test_separate_thermal_and_land_cover():
    def predict(ref, x):
        if "/thermal/" in ref:
            return [[0.95, 0.9, 0.01, 0.05]]
        return scores([1])

    streams = [stream("thermal", ["same"]), stream("multi", ["same"])]
    result = run(streams, predict, workers=2)
    assert not result["fusion"]
    assert result["families"]["thermal"]["rows"]["same"]["accepted"]
    with pytest.raises(ValueError, match="both aligned"):
        run(streams, predict, fuse=True)


def test_bad_inputs_and_predictions():
    item = stream("multi", ["x"])
    for options in ({"limit": 4}, {"workers": 0}, {"threshold": 1.5}):
        with pytest.raises(ValueError):
            run([item], None, **options)
    for streams in ([item, item], [], [stream("multi", ["a", "a"])]):
        with pytest.raises(ValueError):
            run(streams, None)
    with pytest.raises(ValueError, match="shared"):
        run([item, stream("breizh", ["y"])], None, fuse=True)
    for wrong in (np.full((1, 7), np.nan), np.ones((1, 7)), np.ones((1, 2))):
        with pytest.raises(ValueError):
            run([item], lambda ref, x: wrong)
