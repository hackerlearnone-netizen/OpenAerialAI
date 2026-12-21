"""Select weighted cascades on validation data, then summarize held-out metrics."""

from itertools import combinations, product
from statistics import mean, stdev

import torch
from hl.data import write
from safetensors.torch import load_file
from sensors import metrics
from sensors02.routing import criterion

from openaerialai.tracks.prepare import digest

from . import EXTEND, SEEDS, TASKS, verified


def mix(p, keys, weights, t, thermal):
    result = p[keys[0]].clone()
    active = torch.ones(len(result), dtype=torch.bool)
    calls = [len(result)]
    for i, key in enumerate(keys[1:], 1):
        conf = torch.maximum(result, 1 - result).amin(1) if thermal else result.amax(1)
        active &= conf < t
        calls.append(int(active.sum()))
        result[active] = (sum(weights[:i]) * result[active] + weights[i] * p[key][active]) / sum(
            weights[: i + 1]
        )
    return result, calls


def policy(p, y, thermal):
    ids = torch.randperm(len(y), generator=torch.Generator().manual_seed(137))
    a, b = ids[::2], ids[1::2]
    names = sorted(p, key=lambda k: criterion(p[k][a], y[a], thermal))
    q = {k: v[a] for k, v in p.items()}
    baseline = (names[:1], [1], 0.0)

    def rank(candidate):
        z, calls = mix(q, *candidate, thermal)
        return criterion(z, y[a], thermal), sum(calls)

    best = baseline
    score = rank(best)
    for n in range(2, min(len(names), 3) + 1):
        for keys in combinations(names, n):
            for weights in product((1, 2, 4), repeat=n):
                for t in (0.8, 0.95, 1.01):
                    candidate = (keys, weights, t)
                    value = rank(candidate)
                    if value < score:
                        best, score = candidate, value
    z, _ = mix(p, *best, thermal)
    if criterion(z[b], y[b], thermal) >= criterion(p[names[0]][b], y[b], thermal):
        return baseline
    return best


def evaluate(task, saved, yv, yt, novel):
    thermal = task == "thermal"

    def probs(split):
        return {k: (v[split].sigmoid() if thermal else v[split].softmax(1)) for k, v in saved.items()}

    keys, w, t = policy(probs("validation"), yv, thermal)
    p, calls = mix(probs("test"), keys, w, t, thermal)
    return dict(
        order=keys,
        weights=w,
        threshold=t,
        calls=calls,
        test=metrics(task, torch.logit(p, eps=1e-7) if thermal else p, yt, novel),
    )


def targets(bank, task):
    from hl.data import load
    from safetensors import safe_open

    y = {}
    novel = None
    seen = set()
    for split, sha in load(bank / "ready.json")["tasks"][task]["files"].items():
        path = bank / task / (split + ".safetensors")
        if digest(path) != sha:
            raise ValueError("Changed data")
        with safe_open(str(path), framework="pt") as f:
            y[split] = f.get_tensor("y")
            if task == "temporal":
                x = f.get_tensor("x").numpy()
                if split == "test":
                    test = x
                else:
                    seen.update(row.tobytes() for row in x)
    if task == "temporal":
        novel = torch.tensor([row.tobytes() not in seen for row in test])
    return y["validation"], y["test"], novel


def summarize(version, bank, prior, old, out, record):
    tasks = TASKS if version == "03" else dict(EXTEND, detection=("frcnn",))
    weights = {}
    report = {}
    for task, keys in tasks.items():
        runs = {}
        if task != "detection":
            truth = targets(bank if version == "03" else prior, task)
        metric = {"detection": "AP50", "thermal": "macro_ap"}.get(task, "accuracy")
        for seed in (42,) if version == "03" else SEEDS:
            rows = {}
            saved = {}
            for key in keys:
                folder = out / str(seed) / task / key
                row = verified(folder)
                weights[f"{seed}/{task}/{key}/best.safetensors"] = row["sha256"]
                rows[key] = row
                if task != "detection":
                    saved[key] = load_file(str(folder / "pred.safetensors"))
            if saved:
                if version == "04":
                    for key, r in record["tasks"][task]["experts"].items():
                        if key not in saved:
                            f = old / task / key / "pred.safetensors"
                            if digest(f) != r["pred_sha"]:
                                raise ValueError("Modified Sensors02 predictions")
                            saved[key] = load_file(str(f))
                rows["router"] = evaluate(task, saved, *truth)
            runs[str(seed)] = rows
        stats = {}
        for key in rows:
            vals = [r[key]["test"][metric] for r in runs.values()]
            stats[key] = dict(mean=mean(vals), sd=stdev(vals) if len(vals) > 1 else None)
        if version == "04" and task != "detection":
            prev = record["tasks"][task]
            stats["router"]["change_vs_02"] = stats["router"]["mean"] - prev["router"]["test"][metric]
        report[task] = dict(metric=metric, stats=stats, runs=runs)
        print(task, metric, stats, flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", report)
