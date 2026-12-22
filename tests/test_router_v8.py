import numpy as np
import pytest

from tools import router_v8 as v8


def test_optional_experts_only_receive_uncertain_rows():
    refs = {"multi": ["one", "two", "three"], "breizh": ["second"]}
    seen = []

    def get(name, rows):
        seen.append((name, rows.tolist()))
        scores = np.full((len(rows), 7), 1 / 7)
        scores[rows == 0] = np.eye(7)[0]
        return scores

    p, a, trace = v8.execute(
        {"stop": 0.75, "blend": 0.2, "scale": np.ones(7)}, refs, get, 2
    )
    assert seen == [("one", [0, 1]), ("two", [1]), ("three", [1]), ("second", [1])]
    assert list(a) == [0, 0.2] and trace[0] == ["one"]
    assert np.allclose(p.sum(1), 1)


def test_fit_guards_and_private_cache(tmp_path):
    y = np.tile(np.arange(7), 100)
    refs = v8.v7.pool()[1]
    scores = {ref: np.eye(7)[y] for ref in refs}
    for part in ("validation", "test"):
        np.savez(tmp_path / (part + ".npz"), y=y, **scores)
    report = v8.evaluate(tmp_path)
    assert report["v8"]["all_rows"]["macro_f1"] == 1
    assert report["v8"]["calls"] == 1
    assert (tmp_path / "v8-private.json").exists()
    with pytest.raises(ValueError):
        v8.fit(scores, y * 0)
