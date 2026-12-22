"""Validate public metadata without downloading or redistributing checkpoints."""

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def manifest(version):
    path = ROOT / f"releases/open-weights-v{version}/manifest.json"
    return json.loads(path.read_text(encoding="utf8"))["models"]


def test_exact_selection_and_license():
    with (ROOT / "results/weight_release_review.csv").open(encoding="utf8", newline="") as f:
        rows = {r["reference"]: r for r in csv.DictReader(f) if r["release_review"] in {"candidate", "head"}}
    records = manifest(2)
    assert records.keys() == rows.keys()
    assert len(records) == len({r["sha256"] for r in records.values()}) == 100
    assert Counter(r["source"] for r in records.values()) == {
        "EuroSAT-SAR": 19, "Crop": 30, "HIT-UAV": 15, "BreizhCrops": 27, "3DEP": 9
    }
    assert sum(r["head_only"] for r in records.values()) == 13
    for key, r in records.items():
        assert r["file"] == "weights/" + key + ".safetensors"
        assert r["sha256"] == rows[key]["sha256"]
        assert r["source"] == rows[key]["training_source"]
        assert r["head_only"] == (rows[key]["release_review"] == "head")
        is_adapted_moco = r["kind"] == "moco" and not r["head_only"]
        assert r["license"] == ("CC-BY-4.0" if is_adapted_moco else "Apache-2.0")
        assert len(r["labels"]) == len(r["zero_input_scores"])
        assert len(r["mean"]) == len(r["std"]) == r["shape"][0]
        assert min(r["std"]) > 0
        if r["head_only"]:
            assert len(r["zero_embedding_scores"]) == len(r["labels"])
            assert r["embedding_size"] in (512, 1024, 2048)
        if r["parent"]:
            assert records[r["parent"]]["labels"] == r["labels"]


def test_retained_v1():
    records = manifest(2)
    for key, previous in manifest(1).items():
        for field in ("sha256", "labels", "shape", "mean", "std", "test"):
            assert previous[field] == records[key][field]
