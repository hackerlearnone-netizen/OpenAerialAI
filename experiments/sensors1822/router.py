"""V5 uses validation-only selection, temperature scaling and source-specific abstention."""

from itertools import combinations

import torch
from sensors1417.router import scores


def folds(n):
    if n < 8:
        raise ValueError("Insufficient validation units")
    a = torch.randperm(n, generator=torch.Generator().manual_seed(1822))
    return a[: n // 2], a[n // 2 : 3 * n // 4], a[3 * n // 4 :]


def flatten(z, y):
    return z.movedim(1, -1)[y != 255].float(), y[y != 255].long()


def metric(task, p, y):
    c = p.shape[1]
    cm = (c * y + p.argmax(1)).bincount(minlength=c * c).reshape(c, c)
    if task == "sar":
        return float(cm[1, 1] / (cm.sum() - cm[0, 0]).clamp_min(1))
    return float((2 * cm.diag() / (cm.sum(1) + cm.sum(0)).clamp_min(1)).mean())


def panel(outputs, y, domain, ids, limit=65536):
    values = {}
    for k, z in outputs.items():
        values[k], t = flatten(z[ids], y[ids])
    d = domain[ids]
    if y.ndim == 3:
        d = d[:, None, None].expand_as(y[ids])[y[ids] != 255]
    if len(t) > limit:
        r = torch.randperm(len(t), generator=torch.Generator().manual_seed(52))[:limit]
        values = {k: z[r] for k, z in values.items()}
        t, d = t[r], d[r]
    return values, t, d


def mixture(outputs, keys):
    return torch.stack([outputs[k].softmax(1) for k in keys]).mean(0).clamp_min(1e-8).log()


def tune(task, outputs, y, domain):
    _, choose, cal = folds(len(y))
    p, t, _ = panel(outputs, y, domain, choose)
    ranks = []
    for n in range(1, len(p) + 1):
        for keys in combinations(sorted(p), n):
            score = metric(task, mixture(p, keys), t)
            ranks.append((score - 0.002 * (n - 1), keys))
    keys = max(ranks, key=lambda x: x[0])[1]
    p, t, d = panel(outputs, y, domain, cal)
    logits = mixture(p, keys)
    grid = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)

    def calibration(mask):
        a, b = logits[mask], t[mask]
        temp = min(grid, key=lambda u: float(torch.nn.functional.cross_entropy(a / u, b)))
        prob = (a / temp).softmax(1)
        confidence, pred = prob.max(1)
        thresholds = []
        for j in range(a.shape[1]):
            sub = confidence[pred == j]
            thresholds.append(float((sub if len(sub) >= 20 else confidence).quantile(0.1)))
        return dict(temperature=temp, thresholds=thresholds, n=len(t[mask]))

    return dict(
        experts=list(keys),
        pooled=calibration(torch.ones_like(d, dtype=torch.bool)),
        sources={str(int(i)): calibration(d == i) for i in d.unique() if (d == i).sum() >= 32},
    )


def apply_policy(outputs, policy, domain):
    a = mixture(outputs, policy["experts"])
    p = a.exp()
    keep = torch.empty(len(a), dtype=torch.bool)
    calibrated = torch.empty_like(p)
    for i in domain.unique():
        mask = domain == i
        cfg = policy["sources"].get(str(int(i)), policy["pooled"])
        z = (a[mask] / cfg["temperature"]).softmax(1)
        confidence, pred = z.max(1)
        keep[mask] = confidence >= torch.tensor(cfg["thresholds"])[pred]
        calibrated[mask] = z
    return p, calibrated, keep


def quality(task, z, y):
    result = scores(z, y)
    if not result:
        return None
    if task == "sar":
        result["water_iou"] = metric(task, z, y)
    if task == "multi":
        common = [0, 1, 2, 3, 5, 7, 8]
        pred = z.argmax(1)
        result["common_macro_f1"] = sum(
            float(2 * ((pred == j) & (y == j)).sum() / ((pred == j).sum() + (y == j).sum()).clamp_min(1))
            for j in common
        ) / len(common)
    return result


def ece(p, y):
    conf, pred = p.max(1)
    bucket = (conf * 10).long().clamp_max(9)
    errors = torch.zeros(10).scatter_add_(0, bucket, conf - (pred == y).float())
    return float(errors.abs().sum() / len(y))


def route(task, saved, yv, yt, domains, features):
    names = sorted(set(domains["validation"] + domains["test"]))

    def source(k):
        return torch.tensor([names.index(v) for v in domains[k]])

    policy = tune(task, {k: v["validation"] for k, v in saved.items()}, yv, source("validation"))
    policy["domain_names"] = names
    ids = source("test")
    if yt.ndim == 3:
        ids = ids[:, None, None].expand_as(yt)[yt != 255]
    outputs, y, _ = panel(
        {k: v["test"] for k, v in saved.items()},
        yt,
        source("test"),
        torch.arange(len(yt)),
        limit=yt.numel(),
    )
    p, z, keep = apply_policy(outputs, policy, ids)
    center = features["train"].mean(0)
    scale = features["train"].std(0).clamp_min(1e-6)

    def distance(x):
        return ((x - center) / scale).abs().amax(1)

    limit = float(distance(features["validation"][folds(len(yv))[2]]).quantile(0.975))
    policy["shift"] = dict(center=center.tolist(), scale=scale.tolist(), limit=limit)
    shift = distance(features["test"]) > limit
    if yt.ndim == 3:
        shift = shift[:, None, None].expand_as(yt)[yt != 255]
    keep &= ~shift

    def report(mask):
        a = mask & keep
        return dict(
            n=int(mask.sum()),
            shift_flags=int(shift[mask].sum()),
            accepted=int(a.sum()),
            coverage=float(a.sum() / mask.sum()),
            class_coverage=[
                float(keep[mask & (y == j)].float().mean()) if (mask & (y == j)).any() else None
                for j in range(z.shape[1])
            ],
            ece_before=ece(p[mask], y[mask]),
            ece_after=ece(z[mask], y[mask]),
            test=quality(task, z[mask], y[mask]),
            retained=quality(task, z[a], y[a]),
        )

    return dict(
        policy=policy,
        **report(torch.ones_like(keep)),
        sources={names[int(i)]: report(ids == i) for i in ids.unique()},
    ), dict(probabilities=z, accepted=keep, shift=shift, valid=yt != 255)
