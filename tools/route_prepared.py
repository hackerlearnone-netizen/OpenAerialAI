"""Route prepared Open Weights v2 arrays by declared semantics and validation scores."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "releases/open-weights-v2"
SEEDS = (42, 137, 2026)
# Use one comparable validation protocol per representation.
PROTOCOLS = {
    "sar": ("sensors68", "accuracy", "VV,VH"),
    "thermal": ("sensors04", "loss", "gray8"),
    "crop": ("sensors10_13", "macro_f1", "NDVI"),
    "breizh": ("sensors68", "accuracy", "NDVI"),
    "multi": ("sensors14_17", "macro_f1", "B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12"),
    "lidar": ("sensors14_17", "macro_f1", "dx,dy,dz,radius_scaled,height_scaled"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def shortlist(task, catalog):
    study, metric, _ = PROTOCOLS[task]
    runs = read(ROOT / "results" / (study + "_summary.json"))["tasks"][task]["runs"]
    choices = []
    for kind in runs["42"]:
        scores = []
        for seed in SEEDS:
            ref = f"{study}/{seed}/{task}/{kind}"
            if ref not in catalog or catalog[ref]["head_only"]:
                break
            row = runs[str(seed)][kind]
            if row["sha256"] != catalog[ref]["sha256"] or not math.isfinite(row["validation"]):
                raise ValueError(f"Unverified validation record for {ref}")
            scores.append(row["validation"])
        else:
            choices.append({"reference": f"{study}/42/{task}/{kind}", "validation": mean(scores)})
    if not choices:
        raise ValueError("No complete expert for this protocol")
    sign = 1 if metric == "loss" else -1
    return sorted(choices, key=lambda r: (sign * r["validation"], r["reference"]))[:3]


def route(x, channels, source=None):
    if x.ndim not in (3, 4) or not len(x) or x.dtype.kind not in "uif" or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty batch of finite real numbers")
    catalog = read(RELEASE / "manifest.json")["models"]
    tasks = {
        r["task"] for r in catalog.values()
        if r["task"] in PROTOCOLS and r["shape"] == list(x.shape[1:])
        and PROTOCOLS[r["task"]][2] == channels and (source is None or source == r["source"])
    }
    if len(tasks) != 1:
        raise ValueError("Ambiguous or unsupported input. Check source, shape and channel order.")
    task = tasks.pop()
    if task == "thermal" and (x.min() < 0 or x.max() > 255):
        raise ValueError("Thermal intensity must be in [0,255]")
    if task in ("crop", "breizh") and np.abs(x.astype(float)).max() > 1.001:
        raise ValueError("NDVI outside supported range")
    choices = shortlist(task, catalog)
    ref = choices[0]["reference"]
    return {"task": task, "source": catalog[ref]["source"], "reference": ref,
            "sha256": catalog[ref]["sha256"], "validation_metric": PROTOCOLS[task][1],
            "candidates": choices, "experimental": True}


def predict(x, decision, weights):
    """Use repository inference code and link only the verified selected weights."""
    ref = decision["reference"]
    entry = read(RELEASE / "manifest.json")["models"][ref]
    file = weights / entry["file"]
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError("Weight digest mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in ("manifest.json", "inference.py", "models.py"):
            (folder / name).write_bytes((RELEASE / name).read_bytes())
        target = folder / entry["file"]
        target.parent.mkdir(parents=True)
        target.write_bytes(file.read_bytes())
        np.save(folder / "input.npy", x, allow_pickle=False)
        return json.loads(subprocess.check_output(
            [sys.executable, "inference.py", "--model", ref, "--input", "input.npy"], cwd=folder
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prepared numeric .npy batch")
    parser.add_argument("--channels", required=True, choices=sorted({p[2] for p in PROTOCOLS.values()}))
    parser.add_argument("--source", help="Required for NDVI: Crop or BreizhCrops")
    parser.add_argument("--bundle", type=Path, help="Extracted v2 root. Omit for routing only.")
    args = parser.parse_args()
    batch = np.load(args.input, allow_pickle=False)
    result = route(batch, args.channels, args.source)
    if args.bundle:
        result["predictions"] = predict(batch, result, args.bundle)
    print(json.dumps(result, indent=2))
