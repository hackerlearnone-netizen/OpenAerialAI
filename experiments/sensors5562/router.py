"""Fit a two-bin policy on validation only. No test-time label inputs."""

from collections import Counter
from itertools import combinations

import torch
from hl.checkpoint import check
from sensors3745 import metric
from sensors4654.train import batch

from .models import CLASSES, MENUS, columns, logits


def signature(g, x):
    if g == "urban":
        return x[:, 3].flatten(1).std(1)
    if g == "world":
        return x[:, 3].flatten(1).mean(1)
    if g == "forest":
        return x[:, 8]
    if g == "change":
        return (x[:, 6:9] - x[:, 3:6]).abs().flatten(1).mean(1)
    a = x[:, 64:128] if g == "spectra" else x
    return a.diff(dim=1).abs().mean(1)


def options(g):
    return {
        "+".join(ns): ns for size in (1, 2, 3) for ns in combinations(MENUS[g], size)
    }


def choose(g, policy, x, available):
    allowed = set(available)
    valid = {
        key
        for key, ns in options(g).items()
        if all(set(columns(n)) <= allowed for n in ns)
    }
    if not valid:
        raise ValueError("No compatible expert")
    fallback = next(k for k in policy["order"] if k in valid)
    needs = {
        "urban": {3},
        "world": {3},
        "change": set(range(3, 9)),
        "forest": {8},
        "spectra": set(range(64, 128)),
        "hyper": set(range(64)),
    }
    if not needs[g] <= allowed:
        return [fallback] * len(x)
    features = signature(g, x)
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite input")
    keys = [policy["bins"][i] for i in (features >= policy["cut"]).long().tolist()]
    return [k if k in valid else fallback for k in keys]


def update(cm, y, pred, domains, k):
    rows = {}
    for j, d in enumerate(domains):
        rows.setdefault(d, []).append(j)
    for d, ids in rows.items():
        truth = y[ids].long()
        ok = truth != 255
        if not ok.any():
            continue
        counts = torch.bincount(truth[ok] * k + pred[ids][ok], minlength=k * k).view(
            k, k
        )
        cm[d] = cm.get(d, 0) + counts


def report(cm, g):
    if not cm:
        raise ValueError("No scored samples")
    kind = "spectra" if g == "hyper" else g
    result = metric(sum(cm.values()), kind)
    result["domains"] = {d: metric(m, kind)["score"] for d, m in sorted(cm.items())}
    result["domain_support"] = {d: m.sum(1).tolist() for d, m in sorted(cm.items())}
    return result


def quality(r):
    ds = list(r["domains"].values())
    return 0.5 * sum(ds) / len(ds) + 0.25 * min(ds) + 0.25 * r["score"]


def average(ps, names):
    if len(names) == 1:
        return ps[names[0]]
    return torch.stack([ps[n] for n in names]).mean(0)


def probabilities(nets, x):
    ps = {n: logits(net, n, x).softmax(1) for n, net in nets.items()}
    if not all(torch.isfinite(p).all() for p in ps.values()):
        raise ValueError("Nonfinite output")
    return ps


@torch.inference_mode()
def calibrate(g, nets, data, device, deadline):
    x, y, domains = data
    ids = list(torch.arange(len(x)).split(3 if x.ndim == 4 else 2048))
    features = torch.cat([signature(g, batch(x, i, g, "cpu")) for i in ids])
    if not torch.isfinite(features).all():
        raise ValueError("Invalid signature")
    cut = float(features.median())
    actions = options(g)
    cms = [{a: {} for a in actions} for _ in range(3)]
    for i in ids:
        check(deadline)
        ps = probabilities(nets, batch(x, i, g, device))
        groups = (features[i] >= cut).long()
        for a, ns in actions.items():
            pred = average(ps, ns).argmax(1).cpu()
            for j in range(3):
                mask = (
                    groups == j if j != 2 else torch.ones_like(groups, dtype=torch.bool)
                )
                if mask.any():
                    ix = i[mask]
                    update(
                        cms[j][a],
                        y[ix],
                        pred[mask],
                        [domains[t] for t in ix.tolist()],
                        CLASSES[g],
                    )
    scores = [{a: quality(report(cm, g)) for a, cm in row.items() if cm} for row in cms]
    order = sorted(actions, key=lambda a: (-scores[2][a], len(actions[a]), a))
    fixed = next(k for k in order if len(actions[k]) == 1)
    bins = []
    for j in (0, 1):
        count = int(((features >= cut).long() == j).sum())
        if count < 8 or not scores[j]:
            bins.append(order[0])
            continue

        def utility(a, j=j):
            return (
                0.7 * scores[j][a] + 0.3 * scores[2][a] - 0.002 * (len(actions[a]) - 1)
            )

        bins.append(max(order, key=utility))
    return {
        "cut": cut,
        "bins": bins,
        "order": order,
        "fixed": fixed,
        "validation": scores,
    }


@torch.inference_mode()
def assess(g, nets, data, device, deadline, policy=None, v15=None):
    x, y, domains = data
    if len(x) != len(y) or len(x) != len(domains):
        raise ValueError("Bad split")
    cms = {n: {} for n in nets}
    counts = Counter()
    if policy:
        cms.update({"V16": {}, "fixed": {}, "V15": {}})
    for i in torch.arange(len(x)).split(3 if x.ndim == 4 else 2048):
        check(deadline)
        a = batch(x, i, g, device)
        ps = probabilities(nets, a)
        pred = {n: p.argmax(1).cpu() for n, p in ps.items()}
        if policy:
            choices = choose(g, policy, a, range(a.shape[1]))
            counts.update(choices)
            selected = torch.empty_like(next(iter(pred.values())))
            for key in set(choices):
                mask = torch.tensor([k == key for k in choices])
                selected[mask] = average(ps, options(g)[key]).argmax(1).cpu()[mask]
            pred["V16"] = selected
            pred["fixed"] = pred[policy["fixed"]]
            pred["V15"] = average(ps, v15).argmax(1).cpu()
        for n, p in pred.items():
            update(cms[n], y[i], p, [domains[t] for t in i.tolist()], CLASSES[g])
    return {"scores": {n: report(m, g) for n, m in cms.items()}, "routes": dict(counts)}
