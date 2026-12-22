"""Validation-only selection of an operating point per VisDrone class."""

from vision3 import ap50
from vision1012.detection import curve


def subset(rows, predictions, label):
    targets = [{"boxes": [b for b in row["boxes"] if b[0] == label]} for row in rows]
    return targets, [
        filter_row(d, lambda i, d=d: d["labels"][i] == label) for d in predictions
    ]


def filter_row(d, keep):
    indices = [i for i in range(len(d["scores"])) if keep(i)]
    return {key: [d[key][i] for i in indices] for key in ("boxes", "scores", "labels")}


def apply(predictions, policy):
    return [
        filter_row(d, lambda i, d=d: d["scores"][i] >= policy[str(d["labels"][i])])
        for d in predictions
    ]


def calibrate(rows, predictions):
    policy = {}
    for label in range(1, 11):
        gt, p = subset(rows, predictions, label)
        if sum(len(row["boxes"]) for row in gt) < 20:
            policy[str(label)] = 0.3
            continue
        grid = curve(gt, p)
        base = grid[0.3]
        options = [
            t
            for t, r in grid.items()
            if r["fp_per_tile"] <= base["fp_per_tile"]
            and r["recall"] >= base["recall"] - 0.05
        ]
        policy[str(label)] = max(
            options,
            key=lambda t: (grid[t]["f1"], -grid[t]["fp_per_tile"], -abs(t - 0.3)),
        )
    return policy


def report(rows, predictions, policy):
    return {
        "AP50": ap50(rows, predictions, False),
        "small_AP50": ap50(rows, predictions, True),
        "default": curve(rows, predictions)[0.3],
        "calibrated": curve(rows, apply(predictions, policy))[0.05],
    }
