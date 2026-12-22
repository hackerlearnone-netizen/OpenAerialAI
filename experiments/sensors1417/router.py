"""Offline validation-only cascades with a separate abstention calibration fold."""

import torch
from sensors913.router import f1, replay, select


def describe(x):
    x = x.float().flatten(2)
    return torch.cat([x.mean(2), x.std(2), x.amin(2), x.amax(2)], 1)


def calibrate(saved, y, features, cost):
    # Reserve a disjoint third of validation for estimating the two cutoffs.
    ids = torch.randperm(len(y), generator=torch.Generator().manual_seed(1417))
    hold = ids[::3]
    tune = ids[torch.arange(len(ids)) % 3 != 0]
    if len(tune) < 4:
        raise ValueError("Insufficient routing examples")
    p = {k: v["validation"].softmax(1) for k, v in saved.items()}
    policy = select({k: v[tune] for k, v in p.items()}, y[tune], cost)
    z, _, _ = replay({k: v[hold] for k, v in p.items()}, policy, cost)
    train = features["train"]
    center = train.mean(0)
    scale = train.std(0).clamp_min(1e-6)
    shift = ((features["validation"][hold] - center) / scale).abs().amax(1)
    return dict(
        **policy,
        center=center.tolist(),
        scale=scale.tolist(),
        max_shift=float(shift.quantile(0.975)),
        min_confidence=float(z.amax(1).quantile(0.075)),
    )


def scores(z, y):
    if not len(y):
        return None
    return dict(
        accuracy=float((z.argmax(1) == y).float().mean()),
        macro_f1=f1(z, y),
        recall=[
            float((z[y == i].argmax(1) == i).float().mean()) if (y == i).any() else None
            for i in range(z.shape[1])
        ],
    )


def route(saved, yv, yt, features, domains, cost):
    policy = calibrate(saved, yv, features, cost)
    z, calls, ms = replay({k: v["test"].softmax(1) for k, v in saved.items()}, policy, cost)
    shift = (
        ((features["test"] - torch.tensor(policy["center"])) / torch.tensor(policy["scale"]))
        .abs()
        .amax(1)
    )
    ood = shift > policy["max_shift"]
    low = z.amax(1) < policy["min_confidence"]
    keep = ~(ood | low)

    def report(mask):
        accepted = mask & keep
        return dict(
            n=int(mask.sum()),
            accepted=int(accepted.sum()),
            coverage=float(accepted.sum() / mask.sum()),
            shift_flags=int((mask & ood).sum()),
            low_confidence=int((mask & low).sum()),
            test=scores(z[mask], yt[mask]),
            retained=scores(z[accepted], yt[accepted]),
        )

    return dict(
        policy=policy,
        calls=calls,
        estimated_ms=ms,
        **report(torch.ones_like(keep)),
        sources={d: report(torch.tensor([v == d for v in domains])) for d in sorted(set(domains))},
    ), dict(probabilities=z, accepted=keep, shift=shift)
