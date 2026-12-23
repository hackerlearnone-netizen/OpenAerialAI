"""Colab Sensors46–54. Registry is locked before test access."""

import torch
from hl.checkpoint import check
from hl.data import load, write

from openaerialai.tracks.prepare import digest

from .data import prepare as prepare
from .data import read
from .models import BLEND, CANDIDATES, columns
from .train import best, cross_validate, evaluate, rank, restore, train

STAGES = {
    46: ["46-resnet"],
    47: ["47-rare"],
    48: ["48-gate"],
    49: ["49-local"],
    50: ["50-jitter", "50-control", "50-transfer"],
    51: ["51-refine"],
}


def decide(group, report, folds):
    scores = {}
    for n, r in report.items():
        records = [r] + ([f[n] for f in folds] if group == "change" else [])
        scores[n] = sum(rank(item) for item in records) / len(records)
    winner = max(scores, key=scores.get)
    return {
        "choice": winner,
        "ranking": scores,
        "members": list(BLEND[group]) if winner == "mean" else [winner],
    }


def select(bank, out, device, deadline):
    registry = {"version": 15, "private": True, "groups": {}, "sha": {}}
    folds = [load(out / f"fold-{i}" / "held.json") for i in range(2)]
    for group, names in CANDIDATES.items():
        check(deadline)
        dst = out / (group + "-validation.json")
        if not dst.exists():
            nets = {n: restore(bank, out, n, device) for n in names}
            write(
                dst, evaluate(nets, read(bank, group, "validation"), device, deadline)
            )
            del nets
        registry["groups"][group] = decide(group, load(dst), folds)
        for n in names:
            registry["sha"][n] = digest(best(bank, out, n))
    path = out / "router-v15.json"
    if path.exists() and load(path) != registry:
        raise ValueError("Changed routing after selection")
    write(path, registry)
    return registry["groups"]


def choose(registry, group, available):
    if registry["version"] != 15 or not registry["private"]:
        raise ValueError("Wrong registry")
    ranking = registry["groups"][group]["ranking"]
    for key in sorted(
        ranking,
        key=lambda k: (k == registry["groups"][group]["choice"], ranking[k]),
        reverse=True,
    ):
        names = list(BLEND[group]) if key == "mean" else [key]
        if all(set(columns(n)) <= set(available) for n in names):
            return key, names
    raise ValueError("Missing channels")


def benchmark(bank, out, device, deadline):
    reg = load(out / "router-v15.json")
    scores = {}
    for group, names in CANDIDATES.items():
        for n in names:
            if digest(best(bank, out, n)) != reg["sha"][n]:
                raise ValueError(n)
        chosen, _ = choose(reg, group, range(256))
        if chosen != reg["groups"][group]["choice"]:
            raise ValueError("Inconsistent route")
        for part in (
            ["test", "external", "fresh"] if group in ("urban", "world") else ["test"]
        ):
            check(deadline)
            key = group + "-" + part
            path = out / (key + ".json")
            if not path.exists():
                nets = {n: restore(bank, out, n, device) for n in names}
                reports = evaluate(nets, read(bank, group, part), device, deadline)
                write(path, {"selected": chosen, "scores": reports})
                del nets
            scores[key] = load(path)
            write(out / "benchmark.json", scores)
    return scores


def trial(bank, out, task, device, deadline):
    if task in STAGES:
        scores, files = {}, {}
        for name in STAGES[task]:
            check(deadline)
            scores[name], files[name] = train(bank, out, name, device, deadline)
        return {"validation": scores}, files
    if task == 52:
        return cross_validate(bank, out, device, deadline, CANDIDATES["change"])
    if task == 53:
        return select(bank, out, device, deadline), {}
    if task == 54:
        return benchmark(bank, out, device, deadline), {}
    raise ValueError(task)


@torch.inference_mode()
def route(bank, out, group, x, available, device="cpu"):
    """Prepared batch with original column indices. Urban inputs are uint8."""
    reg = load(out / "router-v15.json")
    key, names = choose(reg, group, available)
    a = x.to(device).float() / (255 if group == "urban" else 1)
    from .models import forward

    probs = []
    for n in names:
        if digest(best(bank, out, n)) != reg["sha"][n]:
            raise ValueError(n)
        net = restore(bank, out, n, device)
        probs.append(forward(net, n, a).softmax(1))
    conf, y = torch.stack(probs).mean(0).max(1)
    return key, y, conf
