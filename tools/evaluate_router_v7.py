"""Fit on filtered FRH03, freeze the policy locally, then evaluate on FRH04."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import router_v7 as v7
    from .evaluate_router_v6 import metrics, parcels
else:
    import router_v7 as v7
    from evaluate_router_v6 import metrics, parcels


def compare(x, y, policy, predict):
    refs = v7.validate(policy)
    all_rows = np.ones(len(x), dtype=bool)
    indices = np.arange(len(x))
    scores, alpha, trace = v7.parcels(x, policy, predict)
    keep = scores.max(1) >= policy["accept"]
    combined = alpha > 0
    calls = np.array(list(map(len, trace)))
    # Reproduce V6 separately with its own data-dependent call order.
    baseline, costs = v7.cascade(refs["multi"], lambda k, rows: predict(k, x[rows]), indices, 0.75)
    ndvi = predict(refs["breizh"][0], v7.v6.derive_ndvi(x))
    equal = (baseline + ndvi) / 2
    correct = scores.argmax(1) == y
    previous = baseline.argmax(1) == y
    same_count = np.zeros(len(x), dtype=bool)
    same_count[np.argsort(-baseline.max(1), kind="stable")[:keep.sum()]] = True
    report = {
        "v6_multi": dict(metrics(baseline, y, all_rows), calls_per_parcel=float(costs.mean())),
        "v6_equal": dict(metrics(equal, y, all_rows), calls_per_parcel=float(costs.mean() + 1)),
        "v6_at_v7_count": metrics(baseline, y, same_count),
        "v7": {
            "all": metrics(scores, y, all_rows),
            "accepted": metrics(scores, y, keep),
            "calls_per_parcel": float(calls.mean()),
            "single_family": int((~combined).sum()),
            "second_family": int(combined.sum()),
            "blended": int(((alpha > 0) & (alpha < 1)).sum()),
            "corrected_vs_v6": int((correct & ~previous).sum()),
            "new_errors_vs_v6": int((~correct & previous).sum()),
            "classes": {
                label: dict(count=int((y == i).sum()), coverage=float(keep[y == i].mean()),
                            recall=float(correct[y == i].mean()), v6_recall=float(previous[y == i].mean()))
                for i, label in enumerate(v7.LABELS)
            },
        },
    }
    return report


def evaluate(bank, archive, original, bundle, policy_file):
    fit_x, fit_y, validation = parcels(bank, archive, original, "validation")
    predict = v7.v6.cpu_predictor(bundle, batch_size=256)
    predictions = {
        ref: predict(ref, fit_x if task == "multi" else v7.v6.derive_ndvi(fit_x))
        for task, names in v7.pool()[0].items() for ref in names
    }
    policy, selection = v7.fit(predictions, fit_y)
    policy_file.parent.mkdir(exist_ok=True, parents=True)
    policy_file.write_text(json.dumps(policy, indent=2, allow_nan=False) + "\n", encoding="utf8")
    frozen = v7.v6.read(policy_file)
    x, y, test = parcels(bank, archive, original, "test")
    if set(row.tobytes() for row in fit_x).intersection(row.tobytes() for row in x):
        raise ValueError("Router validation overlaps test")
    return {
        "study": "BreizhCrops FRH03 to FRH04", "seed": 7, "expert_seed": 42,
        "validation_filter": validation, "test_filter": test,
        "selection": selection, "test": compare(x, y, frozen, predict),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "archive", "original", "bundle"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--policy", type=Path, default=Path("artifacts/router-v7/policy.json"))
    args = parser.parse_args()
    report = evaluate(args.bank, args.archive, args.original, args.bundle, args.policy)
    print(json.dumps(report, indent=2, allow_nan=False))
