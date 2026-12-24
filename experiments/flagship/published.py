"""Read published tables as data. Never load competitor models."""

import csv
import io
from collections import defaultdict
from statistics import mean
from urllib.request import urlopen

TORCHGEO_REVISION = "8eba26a478df90a393275782ea2ceb78ea3479e2"
LEADERBOARD_REVISION = "2fd647c76fb2c16f7ca58920729ff9e0610f3d0b"
TORCHGEO_TABLES = tuple(
    f"https://raw.githubusercontent.com/torchgeo/geo-eval-harness/{TORCHGEO_REVISION}/results/models/{name}.csv"
    for name in ("clip_georsclip_vit_h14", "clip_georsclip_vit_l14", "tgeo_dofa_large")
)
BURN_TABLE = (
    "https://raw.githubusercontent.com/The-AI-Alliance/GEO-Bench-2-Leaderboard/"
    f"{LEADERBOARD_REVISION}/results/114be1f0-5a41-43a5-b4e6-7fb683bc01ec/"
    "results_and_parameters.csv"
)
RGB_PROTOCOL = {
    "dataset": "eurosat",
    "method": "linear",
    "metric_name": "accuracy",
    "normalization": "bandspec_zscore",
    "image_size": "224",
    "interpolation": "bilinear",
    "partition": "default",
    "bands": "rgb",
    "seed": "0",
    "n_train": "16200",
    "n_val": "5400",
    "n_test": "5400",
    "c_range_start": "-6.0",
    "c_range_stop": "4.0",
    "c_range_num": "40",
    "merge_val": "True",
    "bootstrap": "200",
}


def table(url):
    with urlopen(url, timeout=45) as response:
        raw = response.read(8 * 1024**2 + 1)
    if len(raw) > 8 * 1024**2:
        raise ValueError(f"Unexpectedly large leaderboard CSV: {url}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def matches_rgb(row):
    return all(row.get(key) == value for key, value in RGB_PROTOCOL.items())


def published_scores():
    rgb = []
    for url in TORCHGEO_TABLES:
        rows = [row for row in table(url) if matches_rgb(row)]
        if len(rows) != 1:
            raise ValueError(
                f"Expected one matching EuroSAT RGB row in {url}, found {len(rows)}"
            )
        row = rows[0]
        rgb.append(
            {
                "model": row["name"],
                "score": float(row["metric_value"]),
                "source": url,
                "ci95": [float(row["ci_lower"]), float(row["ci_upper"])],
            }
        )
    groups = defaultdict(dict)
    # These entries use the full-label, full-fine-tuning track from the same submission.
    names = (
        "clay_v1_base",
        "ssl4eos12_resnet50_sentinel2_all_dino",
        "prithvi_eo_v2_300_tl",
    )
    for row in table(BURN_TABLE):
        if (
            row["dataset"] != "burn_scars"
            or row["Metric"] != "Multiclass_Jaccard_Index"
            or row["backbone"] not in names
            or row["mlflow_run_status"] != "FINISHED"
            or row["frozen_or_full_ft"] != "full_ft"
            or row["partition name"] != "100%"
        ):
            continue
        scores = groups[row["backbone"]]
        seed = row["Seed"]
        if seed in scores:
            raise ValueError(
                f"Duplicate Burn Scars reference seed: {row['backbone']}/{seed}"
            )
        scores[seed] = float(row["test metric"])
    burn = [
        {
            "model": name,
            "score": mean(scores.values()),
            "by_seed": scores,
            "source": BURN_TABLE,
        }
        for name, scores in groups.items()
        if len(scores) == 5
    ]
    if len(burn) != len(names):
        raise ValueError("Published Burn Scars references must have five seeds each")
    return {
        "torchgeo": sorted(rgb, key=lambda row: -row["score"]),
        "geobench2": sorted(burn, key=lambda row: -row["score"]),
    }


def compare(ours, references):
    return [dict(row, difference_pp=100 * (ours - row["score"])) for row in references]
