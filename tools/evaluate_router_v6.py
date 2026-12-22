"""Compare the prepared-input router to its lead model on filtered FRH04 parcels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

if __package__:
    from .router_v6 import PROTOCOLS, cpu_predictor, derive_ndvi, read, run
else:
    from router_v6 import PROTOCOLS, cpu_predictor, derive_ndvi, read, run


def verified(folder, task, split, sha):
    path = folder / task / (split + ".safetensors")
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Input mismatch {task}/{split}")
    return load_file(str(path))


def metrics(scores, y, keep):
    n = int(keep.sum())
    if not n:
        return {"count": 0, "coverage": 0}
    p = scores[keep].argmax(1)
    target = y[keep]
    matrix = np.bincount(7 * target + p, minlength=49).reshape(7, 7)
    f1 = 2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1)).clip(min=1)
    return dict(count=n, coverage=n / len(y), accuracy=float((target == p).mean()),
                macro_f1=float(f1.mean()))


def parcels(bank, archive, original, part):
    import torch

    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    older = read(root / "results/sensors68_summary.json")["cpu"]["tasks"]["breizh"]["files"]
    current = read(root / "results/sensors14_17_summary.json")
    if hashlib.sha256((bank / "ready.json").read_bytes()).hexdigest() != current["cpu_sha"]:
        raise ValueError("Unexpected Sensors14 manifest")
    info = read(bank / "ready.json")["tasks"]["multi"]
    if info["labels"] != ["0", "1", "2", "3", "5", "7", "8"]:
        raise ValueError("Unexpected label mapping")
    test = verified(bank, "multi", part, info["files"][part])
    report13 = read(root / "results/sensors10_13_summary.json")
    if hashlib.sha256((original / "ready.json").read_bytes()).hexdigest() != report13["cpu_sha"]:
        raise ValueError("Unexpected Sensors13 manifest")
    files = read(original / "ready.json")["tasks"]["multi"]["files"]
    seen = set()
    for split in ("train", "validation"):
        raw = verified(original, "multi", split, files[split])
        derived = verified(archive, "breizh", split, older[split])
        if not np.array_equal(raw["y"], derived["y"]) or not np.allclose(
            derive_ndvi(raw["x"]), derived["x"], atol=5e-6, rtol=0
        ):
            raise ValueError("The two historical split representations do not align")
        seen.update(row.tobytes() for row in raw["x"])
    x, y = test["x"], test["y"]
    usable = ((x[:, 2] + x[:, 6]) > 0).any(axis=1)
    reasons = {"original": len(x), "missing": int((~usable).sum())}
    x, y = x[usable], y[usable]
    keep = np.array([row.tobytes() not in seen for row in x])
    reasons["overlap"] = int((~keep).sum())
    return x[keep], y[keep], reasons


def main(bank, archive, original, bundle):
    x, y, reasons = parcels(bank, archive, original, "test")
    ids = list(map(str, range(len(y))))
    streams = [dict(x=x, ids=ids, channels=PROTOCOLS["multi"][2])]
    predict = cpu_predictor(bundle, batch_size=256)
    result = run(streams, predict, derive=True, fuse=True, workers=2)
    all_rows = np.ones(len(y), dtype=bool)
    ref = result["families"]["multi"]["candidates"][0]["reference"]
    lead = predict(ref, x)
    report = {"filter": reasons, "lead": metrics(lead, y, all_rows)}
    dense = lead.astype(float)
    candidates = result["families"]["multi"]["candidates"]
    for expert in candidates[1:]:
        dense += predict(expert["reference"], x)
    report["always_three"] = metrics(dense / len(candidates), y, all_rows)
    for name, group in {**result["families"], "fusion": result["fusion"]}.items():
        rows = [group["rows"][key] for key in ids]
        scores = np.array([r["scores"] for r in rows])
        accepted = np.array([r["accepted"] for r in rows])
        report[name] = {"all": metrics(scores, y, all_rows), "accepted": metrics(scores, y, accepted)}
        if name != "fusion":
            report[name]["calls_per_parcel"] = float(np.mean([len(r["experts"]) for r in rows]))
            if name == "multi":
                adaptive = scores
        else:
            report[name]["disagreements"] = sum(r["reason"] == "family_disagreement" for r in rows)
            matched = np.zeros(len(y), dtype=bool)
            matched[np.argsort(-adaptive.max(1), kind="stable")[:accepted.sum()]] = True
            report["multi_at_fusion_coverage"] = metrics(adaptive, y, matched)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "archive", "original", "bundle"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.bank, args.archive, args.original, args.bundle)
