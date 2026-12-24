"""Prepare and compare our task candidates under external benchmark protocols."""

import argparse
import csv
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import torch
from hl.checkpoint import Pause, check
from hl.data import SOURCES, load, write

from openaerialai.tracks.prepare import _publish, digest

from .data import data_folder, fetch_cached, prepare, stage_base
from .published import compare, matches_rgb, published_scores
from .runner import fit, freeze_json

TRACKS = ("torchgeo", "geobench2")


def burn_folder(root):
    return root / "data/geobenchv2/burn_scars"


def harness(root, *args, deadline):
    check(deadline)
    try:
        subprocess.run(
            [sys.executable, "-m", "geo_eval_harness", *args],
            cwd=root,
            timeout=max(1, deadline - monotonic()),
            check=True,
        )
    except subprocess.TimeoutExpired as error:
        raise Pause("TorchGeo reached the session limit") from error


def stage(root, local, track, deadline):
    root.mkdir(parents=True, exist_ok=True)
    reference_path = root / "published-official.json"
    if not reference_path.exists():
        write(reference_path, published_scores())
    if track == "torchgeo":
        ready = root / "torchgeo-eurosat-ready.json"
        if not ready.exists():
            harness(root, "download", "eurosat", deadline=deadline)
            write(
                ready,
                {"suite": "geo-eval-harness", "version": version("geo-eval-harness")},
            )
        prepare(root, local, ["ucmerced"], deadline)
    else:
        url, sha = SOURCES["burn"]
        archive = burn_folder(root) / "geobench_burn_scars.tortilla"
        if not archive.exists():
            old = root / "sources/burn.archive"
            source = fetch_cached(
                url, old if old.exists() else local / archive.name, sha, deadline
            )
            archive.parent.mkdir(parents=True, exist_ok=True)
            _publish(source, archive)
        if digest(archive) != sha:
            raise ValueError("GEO-Bench-2 archive failed checksum verification")
        base_sha = stage_base(root, local, "prithvi_300", deadline)
        write(
            root / "geobench2-burn-ready.json",
            {"source": url, "archive_sha256": sha, "base_sha256": base_sha},
        )
    print(f"Official benchmark preparation complete: {track}", flush=True)


def rgb_config(root, out, checkpoint, sha):
    return {
        "model": {
            "name": "openaerialai-flagship-rgb",
            "target": "flagship.torchgeo_model.FlagshipRGB",
            "kwargs": {"root": str(root), "checkpoint": str(checkpoint), "sha256": sha},
        },
        "datasets": ["eurosat"],
        "input": {
            "bands": "rgb",
            "partition": "default",
            "normalization": "dataset",
            "image_size": 224,
            "interpolation": "bilinear",
        },
        "classification": {
            "methods": ["linear"],
            "bootstrap_samples": 200,
            "linear": {
                "c_log10_start": -6.0,
                "c_log10_stop": 4.0,
                "c_count": 40,
                "refit_train_val": True,
            },
        },
        "runtime": {"device": "cuda:0", "seed": 0, "batch_size": 16, "workers": 2},
        "output": {"file": str(out / "torchgeo-results.csv"), "resume": True},
    }


def evaluate_rgb(root, out, deadline):
    ready = load(root / "torchgeo-eurosat-ready.json")
    if ready["version"] != version("geo-eval-harness"):
        raise ValueError(
            "Use the same official TorchGeo harness version as preparation"
        )
    info = load(data_folder(root, "ucmerced") / "ucmerced.flagship.json")
    freeze_json(out / "rgb-adaptation-data.json", info)
    path = out / "rgb-adaptation"
    bundle = fit(
        root, "ucmerced", info, "lora", 42, path, deadline, torch.device("cuda")
    )
    config = out / "torchgeo-run.json"
    # JSON is valid YAML, so this runs the official strict configuration parser.
    freeze_json(
        config, rgb_config(root, out, path / "best.safetensors", bundle["sha256"])
    )
    harness(root, "run", "--config", str(config), "--resume", deadline=deadline)
    with (out / "torchgeo-results.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    matched = [
        row
        for row in rows
        if matches_rgb(row) and row["name"] == "openaerialai-flagship-rgb"
    ]
    if len(matched) != 1:
        raise ValueError(
            "TorchGeo did not produce one result matching the published RGB protocol"
        )
    return {
        "metric": "accuracy",
        "score": float(matched[0]["metric_value"]),
        "official_row": matched[0],
        "adaptation": "UC Merced train and validation only",
        "sha256": bundle["sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--run-id", default="flagship-official01")
    parser.add_argument("--minutes", type=int, default=75)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.run_id)
        or not 5 <= args.minutes <= 360
    ):
        parser.error("Use a valid run ID and a time window of 5–360 minutes")
    root = args.root.resolve()
    deadline = monotonic() + 60 * args.minutes
    torch.set_num_threads(2)
    try:
        if args.stage == "prepare":
            stage(root, args.local, args.track, deadline)
            return
        if not torch.cuda.is_available():
            raise RuntimeError("Evaluation needs an L4 or A100")
        out = root / "runs" / args.run_id / args.track
        out.mkdir(parents=True, exist_ok=True)
        suite = version(
            "geo-eval-harness" if args.track == "torchgeo" else "geobenchv2"
        )
        freeze_json(
            out / "identity.json",
            {
                "source": args.source,
                "suite_version": suite,
                "torch": str(torch.__version__),
            },
        )
        if args.track == "torchgeo":
            result = evaluate_rgb(root, out, deadline)
        else:
            from .geobench import evaluate_burn

            result = evaluate_burn(root, out, deadline)
        references = load(root / "published-official.json")[args.track]
        result["published_comparisons"] = compare(result["score"], references)
        summary = out / "official-summary.json"
        write(summary, result)
        print(f"OpenAerialAI {result['metric']}: {result['score']:.2%}", flush=True)
        for row in result["published_comparisons"]:
            print(
                f"{row['model']}: {row['score']:.2%} ({row['difference_pp']:+.2f} pp for OpenAerialAI)",
                flush=True,
            )
        print(f"Official comparison complete: {summary}", flush=True)
    except TimeoutError as error:
        print(f"Paused: {error} Resume with the same settings.", flush=True)
        raise SystemExit(75) from None


if __name__ == "__main__":
    main()
