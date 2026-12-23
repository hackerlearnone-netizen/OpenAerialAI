"""Private detector-to-track evaluation on full aerial frames."""

from collections import defaultdict

import numpy as np
import torch
from renew2.data import crop
from renew2.tracking import associate
from scipy.optimize import linear_sum_assignment
from torchvision.ops import nms

RADIUS = 32
THRESHOLDS = (0.05, 0.15, 0.30, 0.50)
WEIGHTS = {"motion": 0.0, "appearance_motion": 0.45}


@torch.inference_mode()
def predict(image, detector, encoder, device):
    """One 3840 x 2100 RGB frame in. No annotations or prior positions."""
    if image.size != (3840, 2100):
        raise ValueError("Expected native D1 size")
    tiles = [(x, y) for y in (0, 650, 1300) for x in (0, 1200, 2400)]
    boxes, scores, labels = [], [], []
    for start in range(0, len(tiles), 3):
        coords = tiles[start : start + 3]
        pixels = np.stack(
            [
                np.asarray(image.crop((x, y, x + 1440, y + 800)).resize((960, 544)))
                for x, y in coords
            ]
        )
        batch = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(device).float() / 255
        for (x, y), d in zip(coords, detector(batch), strict=True):
            b = d["boxes"].cpu()
            boxes.append(
                b * torch.tensor([1.5, 800 / 544] * 2) + torch.tensor([x, y] * 2)
            )
            scores.append(d["scores"].cpu())
            labels.append(d["labels"].cpu())
    b, s, c = map(torch.cat, (boxes, scores, labels))
    valid = torch.isfinite(b).all(1) & torch.isfinite(s) & (b[:, 2:] > b[:, :2]).all(1)
    keep = torch.where(valid & (s >= min(THRESHOLDS)))[0]
    keep = keep[nms(b[keep], s[keep], 0.45)[:300]]
    if not len(keep):
        return []
    rows = []
    crops = []
    for i in keep:
        center = (b[i, :2] + b[i, 2:]) / 2
        x, y = center.round().int().tolist()
        crops.append(crop(image.crop((x - 48, y - 48, x + 48, y + 48))))
        rows.append(
            {
                "box": b[i].tolist(),
                "xy": center.tolist(),
                "score": float(s[i]),
                "label": int(c[i]),
            }
        )
    vectors = torch.cat(
        [
            encoder(t.to(device).float() / 255).cpu()
            for t in torch.from_numpy(np.stack(crops)).split(64)
        ]
    )
    for row, v in zip(rows, vectors, strict=True):
        row["feature"] = v.tolist()
    return rows


def tracks(frames, threshold, weight):
    points = [
        dict(frame=f, **r)
        for f, rows in sorted(frames.items())
        for r in rows
        if r["score"] >= threshold
    ]
    if not points:
        return []
    features = np.asarray([r.pop("feature") for r in points], dtype=np.float32)
    ids = associate(points, features, weight)
    return [dict(r, track=int(i)) for r, i in zip(points, ids, strict=True)]


def score(truth, predictions):
    """Center-based counts and global trajectory assignment, including misses and false alarms."""
    by_frame = defaultdict(list)
    for p in predictions:
        if p["frame"] not in truth:
            raise ValueError("Unexpected frame")
        by_frame[p["frame"]].append(p)
    links = defaultdict(int)
    last = {}
    tp = fp = fn = switches = ignored = 0
    for f, rows in sorted(truth.items()):
        preds = by_frame[f]
        gt = [r for r in rows if not r.get("ignore")]
        other = [r for r in rows if r.get("ignore")]
        xy = np.array([p["xy"] for p in preds]).reshape(-1, 2)

        def distances(items, xy=xy):
            a = np.array([r["xy"] for r in items]).reshape(-1, 2)
            return np.linalg.norm(a[:, None] - xy[None], axis=-1)

        def match(d):
            i, j = linear_sum_assignment(np.where(d <= RADIUS, d, 1e8))
            return [(a, b) for a, b in zip(i, j, strict=True) if d[a, b] <= RADIUS]

        d = distances(gt)
        hits = match(d)
        for i, j in hits:
            k, t = gt[i]["id"], preds[j]["track"]
            switches += int(k in last and last[k] != t)
            last[k] = t
        free = sorted(set(range(len(preds))) - {j for _, j in hits})
        skip = {free[j] for _, j in match(distances(other)[:, free])}
        for i, j in zip(*np.where(d <= RADIUS), strict=True):
            if j not in skip:
                links[gt[i]["id"], preds[j]["track"]] += 1
        ignored += len(skip)
        tp += len(hits)
        fp += len(preds) - len(hits) - len(skip)
        fn += len(gt) - len(hits)
    if not tp + fn:
        raise ValueError("No eligible labels")
    left = {k: i for i, k in enumerate(sorted({k for k, _ in links}))}
    right = {t: i for i, t in enumerate(sorted({t for _, t in links}))}
    m = np.zeros((len(left), len(right)), dtype=int)
    for (k, t), count in links.items():
        m[left[k], right[t]] = count
    correct = int(m[linear_sum_assignment(-m)].sum())
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "ignored": ignored,
        "switches": switches,
        "precision": tp / max(1, tp + fp),
        "recall": tp / (tp + fn),
        "IDF1": 2 * correct / (2 * tp + fn + fp),
        "MOTA": 1 - (fp + fn + switches) / (tp + fn),
    }


def select(truth, candidates):
    results = []
    for task, frames in sorted(candidates.items()):
        for threshold in THRESHOLDS:
            metrics = score(truth, tracks(frames, threshold, 0.0))
            results.append(dict(detector=task, threshold=threshold, **metrics))
    return max(results, key=lambda r: (r["IDF1"], r["MOTA"], r["threshold"])), results
