"""Experimental multi-family inference for prepared local v2 inputs."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if __package__:
    from .route_prepared import PROTOCOLS, RELEASE, read, route
else:
    from route_prepared import PROTOCOLS, RELEASE, read, route


def derive_ndvi(x):
    """Match Sensors08 interpolation for the 25-date Sensors14 band order."""
    import torch

    if x.ndim != 3 or x.shape[1:] != (10, 25):
        raise ValueError("Expected ten bands and 25 dates")
    red, nir = x[:, 2], x[:, 6]
    # Sensors08 encodes dates with zero red and NIR as zero NDVI.
    if np.any((nir + red <= 0).all(axis=1)):
        raise ValueError("No valid NDVI dates for at least one parcel")
    values = (nir - red) / np.maximum(nir + red, 1e-6)
    return torch.nn.functional.interpolate(
        torch.as_tensor(values[:, None], dtype=torch.float32), 46, mode="linear", align_corners=True
    ).numpy()


def prepare(streams, derive=False):
    """Validate modality declarations. Input items need stable, unique scene or parcel IDs."""
    plans = {}
    for item in streams:
        x = np.asarray(item["x"])
        decision = route(x, item["channels"], item.get("source"))
        ids = item["ids"]
        if not isinstance(ids, list) or len(ids) != len(x) or not all(
            isinstance(i, str) and i.strip() for i in ids
        ) or len(set(ids)) != len(ids):
            raise ValueError("Supply one unique string ID per row in each family")
        task = decision["task"]
        if task in plans:
            raise ValueError(f"Duplicate input for {task}")
        plans[task] = (decision, x, ids)
    if not plans:
        raise ValueError("At least one stream is required")
    if derive:
        if "multi" not in plans or "breizh" in plans:
            raise ValueError("Derivation requires multi and no separate breizh stream")
        _, x, ids = plans["multi"]
        ndvi = derive_ndvi(x.astype(np.float32))
        plans["breizh"] = (route(ndvi, "NDVI", "BreizhCrops"), ndvi, ids)
    return plans


def quality(scores, activation, threshold):
    if activation == "sigmoid":
        confidence = np.maximum(scores, 1 - scores).min(axis=1)
    else:
        confidence = scores.max(axis=1)
    return confidence >= threshold


def evaluate(plan, catalog, predict, limit, threshold):
    decision, x, ids = plan
    record = catalog[decision["reference"]]
    labels, activation = record["labels"], record["activation"]
    total = np.zeros((len(ids), len(labels)), dtype=float)
    used = [[] for _ in ids]
    pending = np.arange(len(ids))
    for count, candidate in enumerate(decision["candidates"][:limit], start=1):
        if not len(pending):
            break
        ref = candidate["reference"]
        if any(catalog[ref][k] != record[k] for k in ("source", "labels", "activation", "shape", "task")):
            raise ValueError(f"Incompatible expert {ref}")
        scores = np.asarray(predict(ref, x[pending]), dtype=float)
        if scores.shape != (len(pending), len(labels)) or not np.isfinite(scores).all():
            raise ValueError(f"Bad scores from {ref}")
        if np.any((scores < 0) | (scores > 1)) or (
            activation == "softmax" and not np.allclose(scores.sum(1), 1, atol=1e-5)
        ):
            raise ValueError(f"Invalid probabilities from {ref}")
        total[pending] += scores
        for i in pending:
            used[i].append(ref)
        avg = total[pending] / count
        pending = pending[~quality(avg, activation, threshold)]
    avg = total / np.array([len(v) for v in used])[:, None]
    accepted = quality(avg, activation, threshold)
    return {
        "source": decision["source"], "activation": activation, "labels": labels,
        "candidates": decision["candidates"][:limit], "validation_metric": decision["validation_metric"],
        "rows": {
            key: {"scores": avg[i].tolist(), "accepted": bool(accepted[i]), "experts": used[i]}
            for i, key in enumerate(ids)
        },
    }


def combine(results, threshold):
    """Only the two BreizhCrops representations share an output ontology."""
    if not {"multi", "breizh"} <= results.keys():
        return {}
    left, right = results["multi"], results["breizh"]
    if any(r["source"] != "BreizhCrops" or r["activation"] != "softmax" for r in (left, right)):
        raise ValueError("Incompatible sources or activations")
    if left["labels"] != right["labels"]:
        raise ValueError("Incompatible label order")
    rows = {}
    for key, a in left["rows"].items():
        if key not in right["rows"]:
            continue
        b = right["rows"][key]
        avg = (np.asarray(a["scores"]) + b["scores"]) / 2
        agree = np.argmax(a["scores"]) == np.argmax(b["scores"])
        reason = None
        if not agree:
            reason = "family_disagreement"
        elif not a["accepted"] or not b["accepted"] or avg.max() < threshold:
            reason = "low_confidence"
        rows[key] = {"scores": avg.tolist(), "accepted": reason is None, "reason": reason,
                     "label": left["labels"][int(avg.argmax())] if reason is None else None}
    return {"labels": left["labels"], "rows": rows, "families": ["multi", "breizh"]}


def run(streams, predict, *, derive=False, fuse=False, limit=3, threshold=0.75, workers=1):
    if limit not in (1, 2, 3) or not 0.5 <= threshold <= 1 or not 1 <= workers <= len(PROTOCOLS):
        raise ValueError("Invalid expert, confidence or worker limit")
    plans = prepare(streams, derive)
    if fuse and not {"multi", "breizh"} <= plans.keys():
        raise ValueError("Fusion needs both aligned BreizhCrops representations")
    if fuse and not set(plans["multi"][2]).intersection(plans["breizh"][2]):
        raise ValueError("No shared parcel IDs")
    catalog = read(RELEASE / "manifest.json")["models"]

    def call(task):
        return evaluate(plans[task], catalog, predict, limit, threshold)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(plans, pool.map(call, plans), strict=True))
    return {
        "experimental": True, "threshold": threshold, "derived_ndvi": derive,
        "families": results, "fusion": combine(results, threshold) if fuse else {},
    }


def cpu_predictor(bundle, batch_size=32):
    """Load checked-in code, reading only hashed tensors from the provided bundle."""
    import torch

    if batch_size <= 0:
        raise ValueError("Invalid batch size")
    sys.path.insert(0, str(RELEASE))
    try:
        import inference
        import models
    finally:
        sys.path.pop(0)
    if any(Path(m.__file__).resolve().parent != RELEASE for m in (models, inference)):
        raise RuntimeError("Conflicting inference modules. Use a fresh CLI process.")
    inference.ROOT = Path(bundle).resolve()
    torch.set_num_threads(1)

    def predict(ref, x):
        net = inference.load_model(ref)
        return np.concatenate([
            inference.predict(ref, x[i:i + batch_size], net).numpy()
            for i in range(0, len(x), batch_size)
        ])

    return predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--derive-ndvi", action="store_true")
    parser.add_argument("--fuse", action="store_true")
    args = parser.parse_args()
    items = read(args.request)["streams"]
    for item in items:
        item["x"] = np.load(args.request.parent / item["path"], allow_pickle=False)
    print(json.dumps(run(items, cpu_predictor(args.bundle), derive=args.derive_ndvi,
                         fuse=args.fuse, limit=args.limit, threshold=args.threshold,
                         workers=args.workers), allow_nan=False))
