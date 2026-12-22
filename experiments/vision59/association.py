"""Association from detections only, with a short gap budget and optional extrapolation."""

import copy

import numpy as np
import torch
from hl.checkpoint import check
from vision4.tracking import features, identity, match, matrix, overlap


@torch.no_grad()
def link(net, events, z, kind, deadline):
    active = {}
    number = 0
    tracks = []
    horizon = 1 if kind == "motion" else 3
    for i, event in enumerate(events):
        check(deadline)
        current = matrix(event)
        active = {k: v for k, v in active.items() if i - v[0] <= horizon}
        ids = [None] * len(current)
        if active and len(current):
            keys = list(active)
            boxes = np.stack([v[1] for v in active.values()])
            gaps = np.array([i - v[0] for v in active.values()])
            if kind == "velocity":
                boxes[:, 2:4] += np.stack([v[2] for v in active.values()]) * gaps[:, None]
            x = features(boxes, current, z, "motion" if kind == "motion" else "hybrid")
            scores = net(torch.from_numpy(x).float()).sigmoid().squeeze(-1).numpy()
            for a, b in match(scores * 0.85 ** (gaps[:, None] - 1), 0.5):
                ids[b] = keys[a]
        for j, row in enumerate(current):
            if ids[j] is None:
                number += 1
                ids[j] = number
                velocity = np.zeros(2, np.float32)
            else:
                step, prev, _ = active[ids[j]]
                velocity = (row[2:4] - prev[2:4]) / (i - step)
            active[ids[j]] = (i, row, velocity)
        tracks.append(dict(frame=event["frame"], ids=ids, xywh=current[:, 2:].tolist()))
    return tracks


def audit(events, tracks):
    last = {}
    count = {}
    switches = breaks = 0
    assigned = []
    for i, (event, row) in enumerate(zip(events, tracks, strict=True)):
        gt = np.asarray(event["gt"], float).reshape(-1, 5)
        boxes = np.asarray(row["xywh"], float).reshape(-1, 4)
        identities = [-1] * len(boxes)
        for a, b in match(overlap(gt[:, 1:], boxes), 0.5):
            key = int(gt[a, 0])
            identities[b] = key
            ident = row["ids"][b]
            if key in last:
                switches += int(last[key][0] != ident)
                breaks += int(last[key][1] < i - 1)
            last[key] = (ident, i)
            count[key] = count.get(key, 0) + 1
        assigned.extend(identities)
    available = {int(r[0]) for e in events for r in e["gt"]}
    return [
        *identity(events, tracks),
        switches,
        breaks,
        len(available) - len(count),
        len(available),
    ], assigned


def scores(totals):
    hit, gt, det, switches, breaks, lost, n = map(int, totals)
    return dict(
        IDF1=2 * hit / max(1, gt + det),
        IDPrecision=hit / max(1, det),
        IDRecall=hit / max(1, gt),
        truth=gt,
        detections=det,
        switches=switches,
        fragmentations=breaks,
        never_matched=lost,
        vehicles=n,
    )


def evaluate(net, clips, kind, deadline):
    cpu = copy.deepcopy(net).cpu().eval()
    saved = {}
    total = np.zeros(7, np.int64)
    for key, (events, z) in clips.items():
        tracks = link(cpu, events, z, kind, deadline)
        total += audit(events, tracks)[0]
        saved[key] = tracks
    if not total[1] or not total[2]:
        raise ValueError("Missing tracking inputs")
    return scores(total), saved
