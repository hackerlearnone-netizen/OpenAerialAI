"""Compare one result with a dated public leader under an identical protocol."""

import json
from datetime import date
from math import isfinite
from pathlib import Path

FIELDS = (
    "task",
    "dataset_version",
    "split",
    "labels",
    "metric",
    "evaluator",
    "training_rules",
    "inference_rules",
    "direction",
)


def compare(candidate, leader):
    mismatches = [
        k for k in FIELDS if not candidate.get(k) or candidate[k] != leader.get(k)
    ]
    if mismatches:
        return {"status": "incomparable", "fields": mismatches}
    if not leader.get("source", "").startswith("https://"):
        raise ValueError("Supply the dated leaderboard source")
    date.fromisoformat(leader["as_of"])
    if candidate["direction"] not in ("higher", "lower"):
        raise ValueError("Specify metric direction")
    a, b = candidate["score"], leader["score"]
    if not all(isfinite(v) and 0 <= v <= 1 for v in (a, b)):
        raise ValueError("Use normalized scores")
    gain = (a - b) if candidate["direction"] == "higher" else (b - a)
    return {
        "status": "ahead" if gain > 0 else "behind" if gain < 0 else "tied",
        "margin_pp": 100 * gain,
        "as_of": leader["as_of"],
        "source": leader["source"],
        "world_rank": None,
    }


if __name__ == "__main__":
    import sys

    candidate, leader = (json.loads(Path(p).read_bytes()) for p in sys.argv[1:])
    print(json.dumps(compare(candidate, leader), indent=2))
