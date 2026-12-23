"""Colab sensor experiments. Selection is frozen before evaluation."""

import torch
from frontier import fit
from frontier.sensors import weights
from hl.checkpoint import check
from hl.data import load, write
from renew import verify
from safetensors.torch import load_file
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

from .data import paths_for
from .data import prepare as prepare
from .models import SPECS, model


def read(bank, group, part):
    tensor, domains = paths_for(bank, group, part)
    d = load_file(str(tensor))
    if len(domains) != len(d["x"]) or len(domains) != len(d["y"]):
        raise ValueError("Invalid sample counts")
    return d["x"], d["y"], domains


def features(x, group, cols, device):
    return x[:, list(cols)].to(device).float() / (255 if group == "urban" else 1)


def metric(cm, group):
    n = cm.sum(1)
    u = cm.sum(0) + n - cm.diag()
    valid = u > 0
    values = cm.diag() / u.clamp_min(1)
    if group == "urban":
        valid[0] = False
    if group == "change":
        valid[0] = False
    if group in ("forest", "spectra"):
        values = 2 * cm.diag() / (n + cm.sum(0)).clamp_min(1)
    return {
        "score": float(values[valid].mean()) if valid.any() else 0.0,
        "per_class": values.tolist(),
        "support": n.tolist(),
    }


@torch.inference_mode()
def evaluate(net, name, data, k, device, deadline, threshold=None):
    group, cols, _ = SPECS[name]
    x, y, domains = data
    cm = {key: torch.zeros((k, k), dtype=torch.long) for key in set(domains)}
    accepted = torch.zeros((k, k), dtype=torch.long)
    hist = torch.zeros(101, dtype=torch.long)
    for ids in torch.arange(len(x)).split(3 if x.ndim == 4 else 4096):
        check(deadline)
        conf, pred = net(features(x[ids], group, cols, device)).softmax(1).max(1)
        if not torch.isfinite(conf).all():
            raise ValueError("Nonfinite confidence")
        pred = pred.cpu()
        conf = conf.cpu()
        # Point and spectral splits each come from one site.
        chunks = (
            [(domains[int(ids[0])], y[ids], pred, conf)]
            if x.ndim == 2
            else [
                (domains[j], y[j], pred[i], conf[i]) for i, j in enumerate(ids.tolist())
            ]
        )
        for domain, target, guess, confidence in chunks:
            a = target.long().flatten()
            b = guess.flatten()
            keep = a != 255
            pairs = a[keep] * k + b[keep]
            scores = confidence.flatten()[keep]
            cm[domain] += torch.bincount(pairs, minlength=k * k).view(k, k)
            hist += torch.bincount((scores * 100).long(), minlength=101)
            if threshold is not None:
                accepted += torch.bincount(
                    pairs[scores >= threshold], minlength=k * k
                ).view(k, k)
    if not hist.sum():
        raise ValueError("Empty evaluation")
    full = metric(sum(cm.values()), group)
    full["domains"] = {d: metric(m, group)["score"] for d, m in sorted(cm.items())}
    if threshold is None:
        full["threshold"] = (
            int(torch.searchsorted(hist.cumsum(0), hist.sum() * 0.15)) / 100
        )
    else:
        full["accepted"] = metric(accepted, group)
        full["coverage"] = float(accepted.sum() / hist.sum())
    return full


def expert(bank, out, name, device, deadline):
    group, cols, k = SPECS[name]
    folder = out / name
    dense = group not in ("forest", "spectra")
    if not k:
        k = len(load(bank / "classes.json")["labels"])
    cfg = {
        "name": name,
        "classes": k,
        "data": digest(bank / "ready.json"),
        "batch": 3 if dense else 256,
        "seed": 42,
        "epochs": 8 if group == "urban" else 20,
        "lr": 0.00045 if dense else 0.002,
    }
    if (folder / "result.json").exists():
        if load(folder / "fit.json")["config"] != cfg:
            raise ValueError("Incompatible saved run")
        return verify(folder)
    x, y, _ = read(bank, group, "train")
    validation = read(bank, group, "validation")
    w = weights(y, k).to(device)
    if name == "38-balanced":
        counts = torch.stack(
            [torch.bincount(mask.flatten().long(), minlength=k)[:k] for mask in y]
        )
        presence = counts > 0
        rarity = (len(y) / presence.sum(0).clamp_min(1)).sqrt().clamp_max(8)
        sampler = (presence * rarity).amax(1).clamp_min(1)

    def loss(net, ids):
        if name == "38-balanced" and torch.rand(()).item() < 0.5:
            ids = torch.multinomial(sampler, len(ids), replacement=True)
        a = features(x[ids], group, cols, device)
        b = y[ids].to(device).long()
        if a.ndim == 4 and torch.rand(()).item() < 0.5:
            a, b = a.flip(-1), b.flip(-1)
        logits = net(a)
        valid = b != 255
        if not valid.any():
            return logits.sum() * 0
        ce = F.cross_entropy(logits, b, weight=w, ignore_index=255)
        if x.ndim == 2:
            return ce
        p = logits.softmax(1) * valid[:, None]
        truth = F.one_hot(b.masked_fill(~valid, 0), k).movedim(-1, 1) * valid[:, None]
        n = truth.sum((0, 2, 3))
        dice = (2 * (p * truth).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + n + 1)
        return ce + 0.5 * (1 - dice[n > 0].mean())

    def report(net, part):
        # The shared fit routine calls this twice. Both calls use validation only.
        return evaluate(net, name, validation, k, device, deadline)

    torch.manual_seed(42)
    return fit(
        folder, cfg, lambda: model(name, k), device, deadline, len(x), loss, report
    )


def robust(report):
    scores = list(report["domains"].values())
    return 0.5 * report["score"] + 0.25 * sum(scores) / len(scores) + 0.25 * min(scores)


def register(out, names):
    groups = {}
    for name in names:
        folder = out / name
        record = load(folder / "fit.json")
        report = load(folder / "result.json")
        if digest(folder / "best.safetensors") != record["sha"]:
            raise ValueError("Changed checkpoint")
        group, cols, _ = SPECS[name]
        groups.setdefault(group, []).append(
            {
                "name": name,
                "rank": robust(report),
                "score": report["score"],
                "threshold": report["threshold"],
                "sha": record["sha"],
                "classes": record["config"]["classes"],
                "channels": list(cols),
            }
        )
    for entries in groups.values():
        entries.sort(key=lambda r: -r["rank"])
    result = {"version": 13, "private": True, "groups": groups}
    write(out / "router-v13.json", result)
    return result


def restore(out, entry, device):
    name = entry["name"]
    path = out / name / "best.safetensors"
    if name not in SPECS or digest(path) != entry["sha"]:
        raise ValueError("Invalid model")
    net = model(name, entry["classes"])
    net.load_state_dict(load_file(str(path)))
    return net.to(device).eval()


@torch.inference_mode()
def route(out, group, x, available, device="cpu"):
    registry = load(out / "router-v13.json")
    if registry["version"] != 13 or not registry["private"]:
        raise ValueError("Wrong registry")
    for e in registry["groups"].get(group, []):
        if not set(e["channels"]) <= set(available):
            continue
        net = restore(out, e, device)
        probs = net(features(x, group, e["channels"], device)).softmax(1)
        conf, y = probs.max(1)
        return e["name"], y.masked_fill(conf < e["threshold"], 255), conf
    raise ValueError("Missing compatible sensor")


def trial(bank, out, task, device, deadline):
    tasks = load(bank / "ready.json")["tasks"]
    names = [name for name in SPECS if int(name[:2]) in tasks]
    if task < 44:
        scores, files = {}, {}
        for name in names:
            if int(name[:2]) == task:
                scores[name], files[name] = expert(bank, out, name, device, deadline)
        return {"validation": scores}, files
    if task == 44:
        index = register(out, names)
        for group, entries in index["groups"].items():
            check(deadline)
            sample = read(bank, group, "validation")[0][:1].clone()
            chosen, _, conf = route(out, group, sample, range(sample.shape[1]), device)
            if chosen != entries[0]["name"] or not torch.isfinite(conf).all():
                raise ValueError("Router validation failed")
        return {g: entries[0] for g, entries in index["groups"].items()}, {}
    index = load(out / "router-v13.json")
    results = {}
    for group, entries in index["groups"].items():
        for part in ["test", "external"] if group in ("urban", "world") else ["test"]:
            check(deadline)
            key = group + "-" + part
            data = read(bank, group, part)
            reports = {}
            for e in entries:
                dst = out / e["name"] / (part + "-benchmark.json")
                if not dst.exists():
                    net = restore(out, e, device)
                    report = evaluate(
                        net,
                        e["name"],
                        data,
                        e["classes"],
                        device,
                        deadline,
                        e["threshold"],
                    )
                    write(dst, report)
                reports[e["name"]] = load(dst)
            results[key] = {"selected": entries[0]["name"], "scores": reports}
            write(out / "benchmark.json", results)
            del data
    return results, {}
