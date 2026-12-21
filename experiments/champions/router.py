"""Router V2. Search on validation probabilities and lock the policy across seeds."""

from itertools import permutations, product
import torch
from arena.trial import score
from hl.checkpoint import check


def validate(p, count, classes):
    if (
        p.shape != (count, classes)
        or not torch.isfinite(p).all()
        or p.min() < 0
        or not torch.allclose(p.sum(1), torch.ones(count), atol=1e-4)
    ):
        raise ValueError("Invalid saved class probabilities")
    return p


def apply(pred, order, thresholds):
    p = pred[order[0]].clone()
    active = torch.ones(len(p), dtype=torch.bool)
    calls = [len(p)]
    for i, (name, t) in enumerate(zip(order[1:], thresholds, strict=True), 1):
        active &= p.amax(1) < t
        calls.append(int(active.sum()))
        p[active] = (p[active] * i + pred[name][active]) / (i + 1)
    return p, calls


def quality(p, y):
    return int((p.argmax(1) == y).sum()), float(
        torch.nn.functional.nll_loss(p.clamp_min(1e-12).log(), y)
    )


def choose(pred, y, deadline):
    # The strongest validation single is always eligible. Only add calls for a
    # gain that also holds on a separate portion of the validation set.
    ids = torch.randperm(len(y), generator=torch.Generator().manual_seed(42))
    search, guard = ids[::2], ids[1::2]
    if not len(guard):
        raise ValueError("Insufficient validation data")
    subset = {k: v[search] for k, v in pred.items()}

    def rank(order, ts):
        p, calls = apply(subset, order, ts)
        correct, nll = quality(p, y[search])
        return (-correct, sum(calls), nll, order, ts)

    single = min(rank((k,), ()) for k in pred)
    best = single
    for n in range(2, min(3, len(pred)) + 1):
        for order in permutations(sorted(pred), n):
            check(deadline)
            for ts in product((0.65, 0.85, 0.95, 0.99, 1.01), repeat=n - 1):
                best = min(best, rank(order, ts))
    baseline = single[3][0]
    policy = single
    if best[0] < single[0]:
        p, _ = apply(pred, *best[3:])
        a, b = quality(p[guard], y[guard])
        c, d = quality(pred[baseline][guard], y[guard])
        if a > c or (a == c and b < d):
            policy = best
    return dict(
        baseline=baseline,
        order=list(policy[3]),
        thresholds=list(policy[4]),
        validation_search=len(search),
        validation_guard=len(guard),
    )


def evaluate(policy, pred, y, labels):
    p, calls = apply(pred, policy["order"], policy["thresholds"])
    single = pred[policy["baseline"]].argmax(1) == y
    routed = p.argmax(1) == y
    return dict(
        test=score(p, y, labels),
        simulated_calls=calls,
        calls_per_image=sum(calls) / len(y),
        wins=int((routed & ~single).sum()),
        losses=int((single & ~routed).sum()),
    )
