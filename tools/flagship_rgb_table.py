"""Regenerate the public EuroSAT comparison from an upstream checkout and our CSV."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from flagship.published import TORCHGEO_REVISION, matches_rgb


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def rank(items):
    unique = {}
    for row, src in items:
        if not matches_rgb(row) or row["num_classes"] != "10":
            continue
        if row["name"] not in unique or float(row["metric_value"]) > float(
            unique[row["name"]][0]["metric_value"]
        ):
            unique[row["name"]] = (row, src)
    result = []
    place = 0
    last = None
    for i, (row, src) in enumerate(
        sorted(
            unique.values(),
            key=lambda pair: (-float(pair[0]["metric_value"]), pair[0]["name"]),
        ),
        1,
    ):
        score = float(row["metric_value"])
        if score != last:
            last, place = score, i
        result.append(
            {
                "rank": place,
                "name": row["name"],
                "accuracy": row["metric_value"],
                "lower": row["ci_lower"],
                "upper": row["ci_upper"],
                "pool": row.get("pool", ""),
                "config_hash": row["config_hash"],
                "source": src,
            }
        )
    return result


def generate(reference, private):
    head = subprocess.check_output(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != TORCHGEO_REVISION:
        raise ValueError("Use the pinned reference checkout")
    (local,) = rows(private / "torchgeo-results.csv")
    report = json.loads((private / "official-summary.json").read_bytes())
    if (
        local != report["official_row"]
        or not matches_rgb(local)
        or float(local["metric_value"]) != report["score"]
    ):
        raise ValueError("Inconsistent private results")
    files = sorted((reference / "results/models").rglob("*.csv"))
    items = [
        (
            row,
            f"https://github.com/torchgeo/geo-eval-harness/blob/{head}/{p.relative_to(reference).as_posix()}",
        )
        for p in files
        for row in rows(p)
        if matches_rgb(row)
    ]
    if len(files) != 177 or len(items) != 105 or len(rank(items)) != 103:
        raise ValueError("Incomplete or changed reference checkout")
    result = rank(items + [(local, "local run, not submitted")])
    target = ROOT / "results/flagship_rgb_comparison.csv"
    with target.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    with (ROOT / "results/flagship_rgb01.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(local), lineterminator="\n")
        writer.writeheader()
        writer.writerow(local)
    print(len(result), next(r for r in result if r["name"] == local["name"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("private", type=Path)
    opts = parser.parse_args()
    generate(opts.reference, opts.private)
