import json

import numpy as np
import pytest

from tools import router_v7 as v7


def distribution(label, confidence):
    row = np.full(7, (1 - confidence) / 6)
    row[label] = confidence
    return row


def sample_policy():
    refs, hashes = v7.pool()
    return dict(schema=7, first="multi", mode="conditional", labels=v7.LABELS,
                refs=refs, hashes=hashes, escalate=0.75, accept=0.7,
                weights=[0.0] * (7 * (len(v7.BINS) + 1)))


def test_gate_learns_when_second_family_improves():
    a = np.array([distribution(0, .8)] * 100 + [distribution(2, .6)] * 100)
    b = np.array([distribution(1, .9)] * 200)
    weights = v7.fit_gate(a, b, np.repeat([0, 1], 100))
    assert weights[v7.buckets(a)[0]] == 0
    assert weights[v7.buckets(a)[-1]] > 0.8


def test_conditional_calls_and_fusion():
    policy = sample_policy()
    policy["weights"][v7.buckets(np.array([distribution(0, .6)]))[0]] = .5
    calls = []

    def get(name, rows):
        calls.append((name, rows.tolist()))
        if name in policy["refs"]["breizh"]:
            return np.array([distribution(1, .9)])
        return np.array([distribution(0, .6 if r else .95) for r in rows])

    scores, alpha, trace = v7.execute(policy, v7.validate(policy), get, 2)
    assert [rows for _, rows in calls] == [[0, 1], [1], [1], [1]]
    assert len(trace[0]) == 1 and len(trace[1]) == 4
    assert alpha.tolist() == [0, .5]
    assert np.allclose(scores[1], (distribution(0, .6) + distribution(1, .9)) / 2)
    assert scores[1].max() < policy["accept"]


def test_fit_deterministic_and_matches_inference():
    y = np.tile(np.arange(7), 120)
    refs = v7.pool()[0]
    a = np.array([distribution(i, .88) for i in y])
    preds = {ref: a for ref in refs["multi"] + refs["breizh"]}
    p, details = v7.fit(preds, y)
    assert p == v7.fit(preds, y)[0]
    assert sum(details["fold_sizes"]) == len(y)
    assert details["selected"]["calls"] == 1
    scores, alpha, _ = v7.execute(p, refs, lambda key, rows: preds[key][rows], len(y))
    assert np.allclose(scores, a) and not alpha.any()
    assert p["accept"] <= .88


@pytest.mark.parametrize("field,value", [
    ("hashes", {}), ("accept", float("nan")), ("schema", 6), ("first", "sar"),
    ("weights", [1]), ("weights", [1.1] * 35), ("labels", ["0"]),
])
def test_mismatched_policy_rejected(field, value):
    p = sample_policy()
    p[field] = value
    with pytest.raises(ValueError):
        v7.validate(p)


def test_parallel_fallback_and_abstention():
    pytest.importorskip("torch")
    p = sample_policy()
    p["first"] = "breizh"
    p["accept"] = 1.01

    def predict(key, x):
        if "/thermal/" in key:
            return np.array([[.1, .98, .04, .01]])
        assert "/breizh/" in key and x.shape == (1, 1, 46)
        return np.array([distribution(0, .99)])

    streams = [
        dict(x=np.ones((1, 10, 25)), channels=v7.v6.PROTOCOLS["multi"][2], ids=["a"]),
        dict(x=np.ones((1, 1, 256, 320)), channels="gray8", ids=["a"]),
    ]
    result = v7.run(streams, p, predict, workers=2)["families"]
    assert result["multi"]["rows"]["a"]["label"] is None
    assert result["thermal"]["policy"] == "v6"


def test_matching_streams_are_checked_and_not_double_counted():
    pytest.importorskip("torch")
    streams = [
        dict(x=np.ones((1, 10, 25)), channels=v7.v6.PROTOCOLS["multi"][2], ids=["a"]),
        dict(x=np.zeros((2, 1, 46)), channels="NDVI", source="BreizhCrops", ids=["b", "a"]),
    ]
    def predict(key, x):
        assert len(x) == 1
        return np.array([distribution(0, .95)])

    result = v7.run(streams, sample_policy(), predict)
    assert result["paired_inputs"] == 1
    assert list(result["families"]["breizh"]["rows"]) == ["b"]
    streams[1]["x"][1] = .4
    with pytest.raises(ValueError, match="Inconsistent"):
        v7.run(streams, sample_policy(), predict)


def test_real_pilot_accounting():
    results = v7.v6.RELEASE.parents[1] / "results"
    data = json.loads((results / "router_v7_pilot.json").read_text())
    prev = json.loads((results / "router_v6_pilot.json").read_text())
    assert data["test_filter"] == prev["filter"]
    for key in ("multi", "fusion"):
        branch = data["test"]["v6_multi" if key == "multi" else "v6_equal"]
        for metric in ("accuracy", "macro_f1", "count"):
            assert branch[metric] == pytest.approx(prev[key]["all"][metric])
    v = data["test"]["v7"]
    assert v["single_family"] + v["second_family"] == v["all"]["count"]
    assert v["accepted"]["count"] == data["test"]["v6_at_v7_count"]["count"]
    delta = v["all"]["accuracy"] - data["test"]["v6_multi"]["accuracy"]
    assert delta * v["all"]["count"] == pytest.approx(v["corrected_vs_v6"] - v["new_errors_vs_v6"])
