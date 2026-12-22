"""Vehicle retrieval and point association using independent identity splits."""

from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in (32, 64, 96, 128):
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, stride=2, padding=1),
                    nn.GroupNorm(8, width),
                    nn.SiLU(),
                ]
            )
            channels = width
        self.encoder = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 96)
        )

    def forward(self, x):
        return F.normalize(self.encoder(x), dim=1)


def triplets(rows):
    by_id = defaultdict(list)
    for i, row in enumerate(rows):
        by_id[row["id"]].append(i)
    rng = np.random.default_rng(41)
    indices = []
    identities = list(by_id)
    if len(identities) < 2:
        raise ValueError("Insufficient vehicle identities")
    for ident, group in by_id.items():
        if len(group) < 2:
            continue
        other = [k for k in identities if k != ident]
        for i in group:
            positives = [
                j for j in group if rows[j].get("camera") != rows[i].get("camera")
            ]
            if not positives:
                positives = [
                    j for j in group if abs(rows[i]["frame"] - rows[j]["frame"]) >= 5
                ]
            if not positives:
                continue
            indices.append(
                [i, rng.choice(positives), rng.choice(by_id[rng.choice(other)])]
            )
    if not indices:
        raise ValueError("No positive pairs")
    return torch.tensor(indices, dtype=torch.long)


def retrieval(features, rows, task, part):
    ids = np.array([r["id"] for r in rows])
    frames = np.array([r["frame"] for r in rows])
    cameras = np.array([r.get("camera", "") for r in rows])
    if task == "sim" and part == "test":
        queries = np.array([r["query"] for r in rows])
    else:
        queries = np.zeros(len(rows), bool)
        queries[np.unique(ids, return_index=True)[1]] = True
    gallery = ~queries
    ranks = []
    aps = []
    for i in np.flatnonzero(queries):
        mask = gallery.copy()
        if task == "air":
            mask &= frames >= frames[i] + 10
        else:
            mask &= cameras != cameras[i]
        if not np.any(mask & (ids == ids[i])):
            continue
        order = np.argsort(-(features[mask] @ features[i]), kind="stable")
        hits = np.flatnonzero(ids[mask][order] == ids[i]) + 1
        ranks.append(hits[0])
        aps.append(float(np.mean(np.arange(1, len(hits) + 1) / hits)))
    if not ranks:
        raise ValueError("No eligible retrieval queries")
    return {
        "queries": int(queries.sum()),
        "eligible": len(ranks),
        "rank1": float(np.mean(np.array(ranks) == 1)),
        "mAP": float(np.mean(aps)),
    }


def associate(points, features, weight=0.45):
    """No identity labels are consumed during association."""
    active = {}
    next_id = 0
    groups = defaultdict(list)
    for i, row in enumerate(points):
        groups[row["frame"]].append(i)
    ids = np.empty(len(points), dtype=int)
    for frame, indices in sorted(groups.items()):
        xy = np.array([points[i]["xy"] for i in indices], float)
        feat = features[indices]
        active = {k: v for k, v in active.items() if frame - v[0] <= 3}
        keys = list(active)
        matches = {}
        if keys:
            centers = np.array(
                [
                    pos + velocity * (frame - t)
                    for t, pos, velocity, _ in active.values()
                ]
            )
            appearance = np.array([v[-1] for v in active.values()])
            distance = np.linalg.norm(centers[:, None] - xy[None], axis=2)
            cost = distance / 100 + weight * (1 - appearance @ feat.T)
            cost[distance > 110] = 1e5
            left, right = linear_sum_assignment(cost)
            matches = {
                j: keys[i] for i, j in zip(left, right, strict=True) if cost[i, j] < 1.3
            }
        for j, i in enumerate(indices):
            if j in matches:
                k = matches[j]
                last, pos, velocity, old = active[k]
                velocity = 0.3 * velocity + 0.7 * (xy[j] - pos) / (frame - last)
                vec = 0.75 * old + 0.25 * feat[j]
            else:
                k = next_id
                next_id += 1
                velocity = np.zeros(2)
                vec = feat[j]
            active[k] = (frame, xy[j], velocity, vec / max(1e-8, np.linalg.norm(vec)))
            ids[i] = k
    return ids


def tracking(features, rows, weight):
    points = [{"frame": r["frame"], "xy": r["xy"]} for r in rows]
    pred = associate(points, features, weight)
    _, truth = np.unique([r["id"] for r in rows], return_inverse=True)
    cm = np.zeros((truth.max() + 1, pred.max() + 1), int)
    np.add.at(cm, (truth, pred), 1)
    a, b = linear_sum_assignment(-cm)
    last = {}
    switches = 0
    for original, track in zip(truth, pred, strict=True):
        switches += int(original in last and last[original] != track)
        last[original] = track
    return {
        "IDF1": float(cm[a, b].sum() / len(rows)),
        "switches": switches,
        "tracks": int(pred.max() + 1),
        "observations": len(rows),
    }
