"""Matched controls and validation-only routing for Sensors28–36."""

from pathlib import Path

import torch
from hl.checkpoint import check
from hl.data import load, write
from renew import verify
from renew.world import Segmenter
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

from . import fit
from .data import GROUPS

# Channels in prepared banks. No automatic guesses about raw products.
RECIPES = {
    28: {"rgb": (0, 1, 2), "thermal": (3,)},
    29: {"fusion": (0, 1, 2, 3)},
    30: {"rgb": (0, 1, 2), "nir": (0, 1, 2, 3), "nir_swir": tuple(range(6))},
    31: {"rgb": (0, 1, 2), "sar": (6, 7, 8), "rgb_sar": (0, 1, 2, 6, 7, 8)},
    32: {"rgb": (0, 1, 2), "als": tuple(range(3, 8)), "rgb_als": tuple(range(8))},
    33: {"height": tuple(range(6))},
    34: {"mlp": tuple(range(64)), "wide": tuple(range(64))},
    35: {"latest": (6, 7, 8), "pair": (3, 4, 5, 6, 7, 8), "series": tuple(range(9))},
}
CLASSES = {28: 10, 29: 10, 30: 11, 31: 11, 32: 2, 33: 1, 34: 4, 35: 2}
DENSE = {28, 29, 30, 31, 35}


def model(task, name):
    channels = len(RECIPES[task][name])
    k = CLASSES[task]
    if task in DENSE:
        net = Segmenter()
        net.first[0] = nn.Conv2d(channels, 32, 3, padding=1)
        net.last[-1] = nn.Conv2d(32, k, 1)
        return net
    width = 128 if name == "wide" else 64
    net = nn.Sequential(
        nn.Linear(channels, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, k),
    )
    if task == 33:
        return nn.Sequential(net, nn.Softplus())
    return net


def read(bank, task, part):
    key = "height" if task == 33 else GROUPS[task]
    d = load_file(str(bank / f"{key}-{part}.safetensors"))
    return d["x"], d["y"]


def weights(y, k):
    counts = torch.bincount(y.reshape(-1).long(), minlength=k)[:k].float()
    w = (counts.max() / counts.clamp_min(1)).sqrt().clamp_max(32)
    return w / w.mean()


def inputs(x, task, name, device):
    return x[:, list(RECIPES[task][name])].to(device).float() / (
        255 if task in (28, 29) else 1
    )


def metrics(cm, task):
    n = cm.sum(1)
    union = n + cm.sum(0) - cm.diag()
    iou = cm.diag() / union.clamp_min(1)
    f1 = 2 * cm.diag() / (n + cm.sum(0)).clamp_min(1)
    valid = union > 0
    if task in (28, 29):
        valid[0] = False
    if not valid.any():
        raise ValueError("No eligible labels")
    if task == 35:
        if not n[1]:
            raise ValueError("No changed pixels")
        score = iou[1]
    elif task in DENSE:
        score = iou[valid].mean()
    else:
        score = f1[valid].mean()
    return {
        "score": float(score),
        "support": n.tolist(),
        "IoU": iou.tolist(),
        "F1": f1.tolist(),
    }


def expert(bank, out, task, name, device, deadline):
    folder = out / str(task) / name
    k = CLASSES[task]
    cfg = {
        "task": task,
        "model": name,
        "channels": list(RECIPES[task][name]),
        "data": digest(bank / "ready.json"),
        "seed": 42,
        "batch": 4 if task in DENSE else 256,
        "epochs": 10 if task in (28, 29, 34) else 24,
        "lr": 0.0004 if task in DENSE else 0.002,
        "initialization": "random",
    }
    if (folder / "result.json").exists():
        if cfg != load(folder / "fit.json")["config"]:
            raise ValueError("Changed expert")
        return verify(folder)
    x, y = read(bank, task, "train")
    vx, vy = read(bank, task, "validation")
    w = None if task == 33 else weights(y, k).to(device)

    def loss(net, ids):
        a = inputs(x[ids], task, name, device)
        b = y[ids].to(device)
        if task == 33:
            return F.smooth_l1_loss(net(a).flatten(), b.float())
        if task in DENSE and torch.rand(()).item() < 0.5:
            a, b = a.flip(-1), b.flip(-1)
        pred = net(a)
        valid = b != 255
        if not valid.any():
            return pred.sum() * 0
        ce = F.cross_entropy(pred, b.long(), weight=w, ignore_index=255)
        if task not in DENSE:
            return ce
        p = pred.softmax(1)
        targets = F.one_hot(b.masked_fill(~valid, 0).long(), k).movedim(-1, 1)
        p = p * valid[:, None]
        targets = targets * valid[:, None]
        support = targets.sum((0, 2, 3))
        dice = (2 * (p * targets).sum((0, 2, 3)) + 1) / (support + p.sum((0, 2, 3)) + 1)
        return ce + 0.5 * (1 - dice[support > 0].mean())

    def evaluate(net, part):
        a, b = (vx, vy) if part == "validation" else read(bank, task, part)
        cm = torch.zeros((k, k), dtype=torch.long)
        error = 0.0
        for idx in torch.arange(len(a)).split(cfg["batch"]):
            check(deadline)
            preds = net(inputs(a[idx], task, name, device)).cpu()
            if task == 33:
                error += float((preds.flatten() - b[idx]).abs().sum())
            else:
                gt = b[idx].long()
                keep = gt != 255
                cm += torch.bincount(
                    k * gt[keep] + preds.argmax(1)[keep], minlength=k * k
                ).view(k, k)
        if task == 33:
            return {
                "score": -error / len(a),
                "MAE_m": error / len(a),
                "constant_MAE_m": float((b - y.median()).abs().mean()),
            }
        return metrics(cm, task)

    torch.manual_seed(42)
    return fit(
        folder, cfg, lambda: model(task, name), device, deadline, len(x), loss, evaluate
    )


def trial(bank, out, task, device, deadline):
    if task == 36:
        registry = register(out, load(bank / "ready.json")["tasks"])
        winners = {}
        for family in FAMILIES:
            check(deadline)
            choices = compatible(registry, family, range(64))
            if not choices:
                continue
            _, key, name = choices[0]
            x, _ = read(bank, key, "test")
            selected, pred = route_family(out, family, x[:2], range(x.shape[1]), device)
            if not torch.isfinite(pred).all():
                raise ValueError("Invalid predictions")
            winners[family] = {
                "expert": selected,
                "test": load(out / str(key) / name / "result.json"),
            }
            del x
        return {"route_count": len(registry["tasks"]), "selected": winners}, {}
    reports, files = {}, {}
    for name in RECIPES[task]:
        check(deadline)
        reports[name], files[name] = expert(bank, out, task, name, device, deadline)
        print(task, name, reports[name], flush=True)
    return reports, files


def register(out, tasks):
    registry = {"version": 11, "private": True, "tasks": {}}
    for task in tasks:
        if task == 36:
            continue
        entries = []
        for name, cols in RECIPES[task].items():
            folder = out / str(task) / name
            state = load(folder / "fit.json")
            best = folder / "best.safetensors"
            if state["sha"] != digest(best) or state["config"]["channels"] != list(
                cols
            ):
                raise ValueError("Changed weights")
            entries.append(
                {
                    "name": name,
                    "validation": state["score"],
                    "sha": state["sha"],
                    "path": best.relative_to(out).as_posix(),
                    "channels": list(cols),
                }
            )
        registry["tasks"][str(task)] = sorted(entries, key=lambda e: -e["validation"])
    if not registry["tasks"]:
        raise ValueError("No sensors to route")
    write(out / "router-v11.json", registry)
    return registry


@torch.inference_mode()
def route(out, task, x, available, device="cpu"):
    """Input is a batch in the same prepared channel layout as training."""
    out = Path(out)
    registry = load(out / "router-v11.json")
    if registry["version"] != 11 or registry["private"] is not True:
        raise ValueError("Router version")
    for e in registry["tasks"].get(str(task), []):
        name = e["name"]
        cols = RECIPES[task][name]
        if not set(cols) <= set(available):
            continue
        path = out / str(task) / name / "best.safetensors"
        if digest(path) != e["sha"] or list(cols) != e["channels"]:
            raise ValueError("Invalid expert")
        net = model(task, name)
        net.load_state_dict(load_file(str(path)))
        net = net.to(device).eval()
        if not len(x) or max(cols) >= x.shape[1]:
            raise ValueError("Wrong prepared channel layout")
        pred = torch.cat(
            [
                net(inputs(chunk, task, name, device)).cpu()
                for chunk in x.split(4 if task in DENSE else 512)
            ]
        )
        return name, pred if task == 33 else pred.softmax(1)
    raise ValueError("No compatible expert")


FAMILIES = {
    "urban": (28, 29),
    "world": (30, 31),
    "forest": (32,),
    "height": (33,),
    "hyper": (34,),
    "change": (35,),
}


def compatible(registry, family, available):
    channels = set(available)
    return sorted(
        (
            (e["validation"], task, e["name"])
            for task in FAMILIES[family]
            for e in registry["tasks"].get(str(task), [])
            if set(e["channels"]) <= channels
        ),
        key=lambda row: -row[0],
    )


def route_family(out, family, x, available, device="cpu"):
    registry = load(Path(out) / "router-v11.json")
    choices = compatible(registry, family, available)
    if not choices:
        raise ValueError("No compatible expert")
    _, task, _ = choices[0]
    name, pred = route(out, task, x, available, device)
    return str(task) + "/" + name, pred
