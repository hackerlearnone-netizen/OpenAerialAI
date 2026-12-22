"""Train association on labeled tracks and evaluate on detector outputs only."""

import numpy as np
import torch
from hl.checkpoint import check
from scipy.optimize import linear_sum_assignment
from torch import nn


def match(score, threshold):
    # Below-threshold edges are dummy assignments.
    a, b = linear_sum_assignment(np.where(score >= threshold, score, 0), maximize=True)
    return [(int(i), int(j)) for i, j in zip(a, b) if score[i, j] >= threshold]


def overlap(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = np.maximum(high - low, 0).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter).clip(1e-6)


def features(left, right, z, kind):
    a, b = left[:, 2:], right[:, 2:]
    distance = (
        np.abs((a[:, :2] + a[:, 2:] / 2)[:, None] - (b[:, :2] + b[:, 2:] / 2)[None]) / a[:, None, 2:]
    )
    shape = np.abs(np.log(a[:, None, 2:] / b[None, :, 2:]))
    motion = np.concatenate([distance.clip(0, 8), shape, overlap(a, b)[:, :, None]], -1)
    if kind == "motion":
        return motion
    x = z[left[:, 0].astype(int)]
    y = z[right[:, 0].astype(int)]
    appearance = np.stack([x @ y.T, np.abs(x[:, None] - y[None]).mean(-1)], -1)
    return appearance if kind == "appearance" else np.concatenate([motion, appearance], -1)


def network(kind):
    return nn.Sequential(
        nn.Linear({"appearance": 2, "motion": 5, "hybrid": 7}[kind], 32),
        nn.GELU(),
        nn.Linear(32, 16),
        nn.GELU(),
        nn.Linear(16, 1),
    )


def matrix(event):
    return np.asarray(event["detections"], np.float32).reshape(-1, 6)


def pairs(clips, kind, device, deadline):
    rng = np.random.default_rng(42)
    batches = []
    for events, z in clips.values():
        for e, f in zip(events, events[1:]):
            check(deadline)
            a, b = matrix(e), matrix(f)
            if not len(a) or not len(b):
                continue
            same = a[:, None, 1] == b[None, :, 1]
            pos = np.flatnonzero(same)
            if not len(pos):
                continue
            neg = np.flatnonzero(~same)
            ids = np.r_[pos, rng.choice(neg, min(len(neg), len(pos) * 4), replace=False)]
            feat = features(a, b, z, kind)
            batches.append((feat.reshape(-1, feat.shape[-1])[ids], same.ravel()[ids]))
    if not batches:
        raise ValueError("Missing training pairs")
    x, y = [
        torch.as_tensor(np.concatenate(v), device=device, dtype=torch.float32) for v in zip(*batches)
    ]
    if not (0 < y.sum() < len(y)):
        raise ValueError("Need positive and negative associations")
    return x, y


def link(net, events, z, kind, deadline):
    previous = np.empty((0, 6), np.float32)
    prev_ids = []
    count = 0
    tracks = []
    for event in events:
        check(deadline)
        current = matrix(event)
        ids = [None] * len(current)
        if len(previous) and len(current):
            f = features(previous, current, z, kind)
            score = net(torch.from_numpy(f).float()).squeeze(-1).sigmoid().detach().numpy()
            for i, j in match(score, 0.5):
                ids[j] = prev_ids[i]
        for i, k in enumerate(ids):
            if k is None:
                count += 1
                ids[i] = count
        tracks.append(dict(frame=event["frame"], ids=ids, xywh=current[:, 2:].tolist()))
        previous, prev_ids = current, ids
    return tracks


def identity(events, tracks):
    # Global one-to-one trajectory assignment based on overlapping boxes at IoU >= .5.
    truth = sorted({r[0] for e in events for r in e["gt"]})
    index = {k: i for i, k in enumerate(truth)}
    n = max((max(row["ids"], default=0) for row in tracks), default=0)
    counts = np.zeros((len(truth), n), np.int64)
    actual = predicted = 0
    for event, row in zip(events, tracks, strict=True):
        gt = np.asarray(event["gt"], np.float32).reshape(-1, 5)
        boxes = np.asarray(row["xywh"], np.float32).reshape(-1, 4)
        actual += len(gt)
        predicted += len(boxes)
        for i, j in zip(*np.where(overlap(gt[:, 1:], boxes) >= 0.5)):
            counts[index[int(gt[i, 0])], row["ids"][j] - 1] += 1
    ii, jj = linear_sum_assignment(counts, maximize=True)
    return int(counts[ii, jj].sum()), actual, predicted


@torch.no_grad()
def evaluate(net, clips, kind, deadline):
    import copy

    cpu = copy.deepcopy(net).cpu().eval()
    totals = np.zeros(3, np.int64)
    saved = {}
    for key, (events, z) in clips.items():
        tracks = link(cpu, events, z, kind, deadline)
        totals += identity(events, tracks)
        saved[key] = tracks
    hit, gt, det = map(int, totals)
    if not gt or not det:
        raise ValueError("No ground truth or detector input")
    return dict(
        IDF1=2 * hit / (gt + det), IDPrecision=hit / det, IDRecall=hit / gt, truth=gt, detections=det
    ), saved
