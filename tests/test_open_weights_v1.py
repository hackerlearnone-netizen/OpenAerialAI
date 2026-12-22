"""Public v1 metadata checks. The packager also runs inference on private inputs."""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "releases/open-weights-v1"


def test_open_weights_v1_selection():
    records = json.loads((SOURCE / "manifest.json").read_text(encoding="utf8"))["models"]
    with (ROOT / "results/weight_release_review.csv").open(encoding="utf8", newline="") as f:
        reviewed = {r["reference"]: r for r in csv.DictReader(f)}
    assert len({v["sha256"] for v in records.values()}) == 42
    assert Counter(r["task"] for r in records.values()) == {"thermal": 15, "temporal": 15, "sar": 12}
    for name, r in records.items():
        review = reviewed[name]
        assert review["release_review"] == "candidate"
        assert review["base_family"] == "own"
        assert review["local_sha256"] == "matched"
        assert r["sha256"] == review["sha256"]
        assert r["source"] == review["training_source"]
        assert r["file"] == f"weights/{name}.safetensors"
        assert r["shape"][0] == len(r["mean"]) == len(r["std"])
        assert min(r["std"]) > 0
        assert len(r["labels"]) == len(r["zero_input_scores"])
        assert r["activation"] == ("sigmoid" if r["task"] == "thermal" else "softmax")
        if r["parent"]:
            parent = records[r["parent"]]
            for field in ("labels", "shape", "task", "kind", "mean", "std"):
                assert parent[field] == r[field]


def test_license_bundle():
    for filename in (
        "CC-BY-4.0.txt", "CC0-1.0.txt", "MIT.txt", "MIT-EuroSAT.txt", "Copernicus-Sentinel.pdf"
    ):
        assert (SOURCE / "licenses" / filename).stat().st_size > 1000
    assert (ROOT / "LICENSE").read_text().strip().startswith("Apache License")
