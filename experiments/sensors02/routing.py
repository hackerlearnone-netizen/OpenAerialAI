"""Validation-only simulated routing on saved predictions."""

from itertools import permutations, product

import torch
from sensors import metrics
from torch.nn import functional as F


def route(probs, order, thresholds, thermal):
    p = probs[order[0]].clone()
    active = torch.ones(len(p), dtype=torch.bool)
    calls = [len(p)]
    for i, (key, t) in enumerate(zip(order[1:], thresholds, strict=True), 1):
        confidence = torch.maximum(p, 1 - p).amin(1) if thermal else p.amax(1)
        active &= confidence < t
        calls.append(int(active.sum()))
        p[active] = (i * p[active] + probs[key][active]) / (i + 1)
    return p, calls


def criterion(p, y, thermal):
    p = p.clamp(1e-7, 1 - 1e-7)
    return float(F.binary_cross_entropy(p, y) if thermal else F.nll_loss(p.log(), y))


def choose(probs, y, thermal):
    ids = torch.randperm(len(y), generator=torch.Generator().manual_seed(42))
    a, b = ids[::2], ids[1::2]
    train = {k: p[a] for k, p in probs.items()}

    def rank(order, ts):
        p, calls = route(train, order, ts, thermal)
        return (criterion(p, y[a], thermal), sum(calls), order, ts)

    single = min(rank((k,), ()) for k in probs)
    best = single
    for n in range(2, min(len(probs), 3) + 1):
        for order in permutations(sorted(probs), n):
            for ts in product((0.65, 0.85, 0.95, 1.01), repeat=n - 1):
                best = min(best, rank(order, ts))
    base = single[2][0]
    routed, _ = route(probs, *best[2:], thermal)
    if criterion(routed[b], y[b], thermal) >= criterion(probs[base][b], y[b], thermal):
        best = single
    return dict(order=list(best[2]), thresholds=list(best[3]), baseline=base)


def compare(task, saved, yv, yt, novel):
    thermal = task == "thermal"

    def probs(split):
        return {k: (v[split].sigmoid() if thermal else v[split].softmax(1)) for k, v in saved.items()}

    policy = choose(probs("validation"), yv, thermal)
    p, calls = route(probs("test"), policy["order"], policy["thresholds"], thermal)
    logits = torch.logit(p, eps=1e-7) if thermal else p
    return dict(policy=policy, calls=calls, test=metrics(task, logits, yt, novel))
