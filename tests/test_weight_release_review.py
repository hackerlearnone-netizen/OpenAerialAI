"""Consistency checks for the published audit snapshot, independent of private data."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def report(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def test_review_matches_selected_weights():
    expected = {k: v["sha256"] for k, v in report("model_registry.json")["models"].items()}
    for study in ("vision4", "sensors09"):
        for path, sha in report(study + "_summary.json")["weights"].items():
            if path.endswith("/best.safetensors"):
                expected[study + "/" + path.removesuffix("/best.safetensors")] = sha
    for key, sha in report("vision3b_best_sha256.json").items():
        expected["vision3b/" + key] = sha
    table = rows("weight_release_review.csv")
    assert len(table) == len(expected) == 211
    assert {r["reference"]: r["sha256"] for r in table} == expected
    assert len(set(expected.values())) == 200
    by_digest = {}
    for row in table:
        sha = row["sha256"]
        assert re.fullmatch("[0-9a-f]{64}", sha)
        decision = row["release_review"], row["local_sha256"]
        assert decision == by_digest.setdefault(sha, decision)
        assert decision[1] in {"matched", "index-only"}
        if decision[0] in {"candidate", "head"}:
            assert row["training_source"] in {"HIT-UAV", "EuroSAT-SAR", "Crop", "BreizhCrops", "3DEP"}
            assert row["base_family"] in {"own", "MoCo", "Chronos-tiny", "Chronos-small"}
    assert Counter(r["release_review"] for r in table) == {
        "candidate": 87, "head": 13, "restricted": 5, "hold": 106
    }
    assert Counter(k for k, status in by_digest.values() if status == "matched") == {
        "candidate": 51, "head": 13, "hold": 28
    }


def test_smart_review_preserves_score_rows():
    scores = rows("smart02_2026-12-21.csv")
    review = rows("smart02_release_review.csv")
    assert len(scores) == len(review) == 162
    for original, decision in zip(scores, review):
        for field in ("panel_method", "model", "kind", "seeds"):
            assert decision[field] == original[field]
        if decision["release_review"] == "candidate-family":
            assert original["model"] not in {"remote", "geo", "OpenAerialAI"}
            assert original["panel_method"].split("-")[0] not in {"aid", "land", "resisc45"}
    assert Counter(r["release_review"] for r in review) == {
        "candidate-family": 84, "hold": 47, "restricted": 10, "review-policy": 21
    }
