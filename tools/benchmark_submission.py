"""Offline staging of benchmark results for human review. No network or publication."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "benchmark-review"
REVISIONS = {
    "torchgeo": "8eba26a478df90a393275782ea2ceb78ea3479e2",
    "geobench2": "2fd647c76fb2c16f7ca58920729ff9e0610f3d0b",
}
COLUMNS = {
    "torchgeo": [
        "dataset",
        "method",
        "metric_name",
        "metric_value",
        "ci_lower",
        "ci_upper",
        "feature_dim",
        "best_c",
        "best_lr",
        "best_batch_size",
        "n_train",
        "n_val",
        "n_test",
        "seed",
        "model",
        "name",
        "normalization",
        "image_size",
        "interpolation",
        "partition",
        "bands",
        "num_classes",
        "config_hash",
        "c_range_start",
        "c_range_stop",
        "c_range_num",
        "merge_val",
        "bootstrap",
        "res",
        "pool",
        "adaptation",
        "decoder",
        "neck",
        "upsampler",
        "epochs",
        "head_lr",
        "backbone_lr",
        "weight_decay",
        "head_dropout",
        "lora_rank",
        "lora_alpha",
        "lora_last_blocks",
        "class_weights",
        "selection_metric",
        "early_stopping_patience",
        "fw_iou",
        "precision",
        "recall",
        "f1",
        "boundary_iou",
        "boundary_iou_width",
        "best_val_epoch",
        "best_val_miou",
        "ece",
        "rms_ce",
        "mce",
        "ece_ts",
        "rms_ce_ts",
        "mce_ts",
        "temperature",
        "calibration_n_bins",
    ],
    "geobench2": [
        "dataset",
        "Metric",
        "experiment_name",
        "partition name",
        "backbone",
        "decoder",
        "batch_size_selection",
        "early_stop_patience",
        "n_trials",
        "Seed",
        "data_percentages",
        "batch_size",
        "weight_decay",
        "lr",
        "test metric",
    ],
}
INFO = {
    "Paper Link": "N/A",
    "Code Repository Link ": "https://github.com/hackerlearnone-netizen/OpenAerialAI",
    "License": "",
    "Number of HPO trials": "",
    "Additional information about submission": "",
    "Comments on new models in submission": "",
    "New model info": [
        {
            "model_display_name": "",
            "model_size": "",
            "unique_backbone_key": "openaerialai_moe",
        }
    ],
}


def template(track):
    entry = {
        "track": track,
        "upstream_revision": REVISIONS[track],
        "name": "openaerialai_moe",
        "scope": "full_moe",
        "package_sha256": "",
        "results_sha256": "",
        "protocol_reference": "",
        "maintainer_response_reference": "",
        "full_moe_eligibility_confirmed": False,
        "training_and_overlap_disclosure": "",
        "router_and_experts": "",
        "reproduction": "",
        "hardware_and_versions": "",
        "required_datasets": [],
        "official_data_verified": False,
        "full_routing_verified": False,
        "protocol_reviewed": False,
        "test_set_history_reviewed": False,
    }
    if track == "torchgeo":
        entry.update(
            wrapper="",
            compatible_catalog_reviewed=False,
            skips_with_reasons={},
            weights_url="",
            weights_sha256="",
            license="",
            wrapper_tests_passed=False,
        )
    else:
        entry.update(additional_info_sha256="")
    return entry


def encode(value):
    return (
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def init(folder, track):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "review.json").write_bytes(encode(template(track)))
    (folder / "results.csv").write_text(
        ",".join(COLUMNS[track]) + "\n", encoding="utf8"
    )
    if track == "geobench2":
        (folder / "additional_info.json").write_bytes(encode(INFO))


def filled(value):
    return isinstance(value, str) and value.strip().lower() not in (
        "",
        "todo",
        "pending",
        "n/a",
        "unknown",
    )


def validate_review(review, track):
    defaults = template(track)
    require(review.keys() == defaults.keys(), "Unexpected review fields")
    for k, v in defaults.items():
        item = review[k]
        if k in ("track", "upstream_revision", "scope"):
            require(item == v, k)
        elif isinstance(v, bool):
            require(item is True, k)
        elif k.endswith("_sha256"):
            require(re.fullmatch("[a-f0-9]{64}", str(item)), k)
        elif k == "required_datasets":
            require(
                isinstance(item, list)
                and item
                and all(map(filled, item))
                and len(item) == len(set(item)),
                k,
            )
        elif k == "skips_with_reasons":
            require(
                isinstance(item, dict)
                and all(filled(a) and filled(b) for a, b in item.items())
                and not set(item).intersection(review["required_datasets"]),
                k,
            )
        else:
            require(filled(item), k)
    require(
        re.fullmatch("openaerialai_moe[a-z0-9_-]*", review["name"]),
        "Use a distinct MoE key",
    )
    if track == "torchgeo":
        require(
            re.fullmatch(r"https://[^\s?@#]+/[^\s?#]+", review["weights_url"]),
            "Require a stable public checkpoint reference without credentials",
        )
        require(
            not review["wrapper"].endswith("FlagshipRGB"),
            "Single encoder is not full MoE",
        )


def rows_from(raw, track):
    reader = csv.DictReader(
        io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True
    )
    require(reader.fieldnames == COLUMNS[track], "Use unchanged upstream CSV header")
    rows = list(reader)
    require(rows, "No observations")
    for row in rows:
        require(None not in row and None not in row.values(), "Ragged CSV")
        require(
            all(not v.lstrip().startswith(("=", "+", "@")) for v in row.values()),
            "Unexpected spreadsheet formula",
        )
        require(filled(row["dataset"]), "Missing dataset")
    return rows


def torchgeo(rows, review):
    seen = set()
    for r in rows:
        require(
            r["name"] == review["name"] and r["model"] == review["wrapper"],
            "Wrong model or wrapper",
        )
        for k in (
            "method",
            "metric_name",
            "partition",
            "bands",
            "normalization",
            "config_hash",
        ):
            require(filled(r[k]), k)
        require(
            int(r["feature_dim"]) > 0 and int(r["n_test"]) > 0 and int(r["seed"]) >= 0,
            "Invalid harness counts",
        )
        require(math.isfinite(float(r["metric_value"])), "Invalid metric")
        key = tuple(
            r[k] for k in ("dataset", "method", "seed", "config_hash", "metric_name")
        )
        require(key not in seen, "Duplicate harness result")
        seen.add(key)


def geobench(rows, review, info):
    require(
        isinstance(info, dict) and info.keys() == INFO.keys(),
        "Check exact additional_info keys including whitespace",
    )
    for k in INFO.keys() - {"New model info", "Number of HPO trials"}:
        require(filled(info[k]) or info[k] == "N/A", k)
    models = info["New model info"]
    require(
        isinstance(models, list)
        and len(models) == 1
        and isinstance(models[0], dict)
        and models[0].keys() == INFO["New model info"][0].keys()
        and all(map(filled, models[0].values())),
        "Expected one documented model",
    )
    require(models[0]["unique_backbone_key"] == review["name"], "Wrong model key")
    groups = {}
    for r in rows:
        require(all(map(filled, r.values())), "Missing GEO-Bench-2 field")
        require(r["backbone"] == review["name"], "Wrong backbone")
        require(
            r["batch_size_selection"] in ("fixed", "optimized"),
            "Invalid batch selection",
        )
        require(
            int(r["batch_size"]) > 0 and int(r["early_stop_patience"]) >= 0,
            "Invalid batch or patience",
        )
        require(
            int(r["n_trials"]) >= 0
            and str(info["Number of HPO trials"]) == r["n_trials"],
            "HPO mismatch",
        )
        for k in ("lr", "weight_decay", "test metric"):
            require(math.isfinite(float(r[k])), k)
        require(
            float(r["lr"]) > 0 and float(r["weight_decay"]) >= 0,
            "Invalid optimizer settings",
        )
        seed = int(r["Seed"])
        key = tuple(v for k, v in r.items() if k not in ("Seed", "test metric"))
        seeds = groups.setdefault(key, set())
        require(seed >= 0 and seed not in seeds, "Invalid or duplicate seed")
        seeds.add(seed)
    require(
        all(len(seeds) >= 5 for seeds in groups.values()),
        "Need five distinct seeds per configuration",
    )


def stage(folder, track):
    review_raw = (folder / "review.json").read_bytes()
    review = json.loads(review_raw)
    validate_review(review, track)
    raw = (folder / "results.csv").read_bytes()
    require(sha(raw) == review["results_sha256"], "Results digest mismatch")
    rows = rows_from(raw, track)
    require(
        {r["dataset"] for r in rows} == set(review["required_datasets"]),
        "Dataset coverage mismatch",
    )
    if track == "torchgeo":
        torchgeo(rows, review)
        files = {f"results/models/{review['name']}.csv": raw}
    else:
        meta = (folder / "additional_info.json").read_bytes()
        require(
            sha(meta) == review["additional_info_sha256"], "Metadata digest mismatch"
        )
        geobench(rows, review, json.loads(meta))
        files = {
            "new_submission/results_and_parameters.csv": raw,
            "new_submission/additional_info.json": meta,
        }
    report = {
        "review_sha256": sha(review_raw),
        "package_sha256": review["package_sha256"],
        "rows": len(rows),
        "files": {k: sha(v) for k, v in files.items()},
        "publication_authorized": False,
    }
    dest = folder / "local-review-only"
    dest.mkdir(exist_ok=False)
    for name, data in files.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (dest / "PRIVATE-AUDIT.json").write_bytes(encode(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "hash", "stage"])
    parser.add_argument("track", choices=REVISIONS)
    parser.add_argument("run")
    args = parser.parse_args()
    require(
        re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}", args.run),
        "Use a short lowercase run ID",
    )
    folder = ROOT / args.track / args.run
    if args.action == "init":
        init(folder, args.track)
        print(folder)
    elif args.action == "hash":
        for name in ["results.csv"] + (
            ["additional_info.json"] if args.track == "geobench2" else []
        ):
            print(name, sha((folder / name).read_bytes()))
    else:
        print(json.dumps(stage(folder, args.track), indent=2))


if __name__ == "__main__":
    main()
