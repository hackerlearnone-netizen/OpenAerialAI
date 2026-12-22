"""Validation-only, source-aware routing. Replay saved outputs to estimate cost."""

from itertools import permutations
from statistics import median
from time import perf_counter

import torch
from sensors import metrics


@torch.no_grad()
def timing(net, x):
    net.eval()
    sample = x[: min(16, len(x))]
    times = []
    for _ in range(4):
        if x.is_cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        net(sample)
        if x.is_cuda:
            torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start) / len(sample))
    return median(times[1:])


def replay(p, policy, cost):
    order = policy["order"]
    z = p[order[0]].clone()
    active = torch.ones(len(z), dtype=torch.bool)
    calls = [len(z)]
    for i, k in enumerate(order[1:], 1):
        active &= z.amax(1) < policy["threshold"]
        calls.append(int(active.sum()))
        z[active] = (z[active] * i + p[k][active]) / (i + 1)
    total = sum(cost[k] * c for k, c in zip(order, calls))
    return z, calls, total / len(z)


def f1(z, y):
    n = z.shape[1]
    cm = (y * n + z.argmax(1)).bincount(minlength=n * n).reshape(n, n)
    return float((2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean())


def select(p, y, cost):
    # Separate search and confirmation subsets within each validation source.
    gen = torch.Generator().manual_seed(913)
    ids = torch.randperm(len(y), generator=gen)
    search, guard = ids[::2], ids[1::2]

    def rank(policy, subset):
        q, calls, ms = replay({k: v[subset] for k, v in p.items()}, policy, cost)
        return f1(q, y[subset]) - 0.005 * ms / max(cost.values()), -ms

    singles = [dict(order=[k], threshold=0.0) for k in sorted(p)]
    base = max(singles, key=lambda a: rank(a, search))
    pool = singles + [
        dict(order=list(order), threshold=t)
        for n in (2, 3)
        for order in permutations(sorted(p), n)
        for t in (0.65, 0.85, 0.95, 1.01)
    ]
    winner = max(pool, key=lambda a: rank(a, search))
    if len(guard) < 2 or rank(winner, guard) <= rank(base, guard):
        return base
    return winner


def route(task, saved, yv, yt, domains, cost):
    result = {}
    output = torch.zeros_like(next(iter(saved.values()))["test"])
    total = 0.0
    for source in sorted(set(domains["test"])):
        val = torch.tensor([s == source for s in domains["validation"]])
        test = torch.tensor([s == source for s in domains["test"]])
        if val.sum() < 4:
            raise ValueError("No matching source validation")

        def subset(split, ids):
            return {k: v[split][ids].softmax(1) for k, v in saved.items()}

        policy = select(subset("validation", val), yv[val], cost)
        z, calls, ms = replay(subset("test", test), policy, cost)
        output[test] = z
        total += ms * len(z)
        result[source] = dict(
            **policy, calls=calls, estimated_ms=ms, test=metrics(task, z, yt[test], None)
        )
    return dict(
        sources=result,
        expert_ms=cost,
        estimated_ms=total / len(yt),
        test=metrics(task, output, yt, None),
    )
