"""Sensors63-70. Continue private experts and compare validation-locked policies."""

from collections import Counter
from itertools import combinations

import torch
from frontier import fit
from frontier.sensors import weights
from hl.checkpoint import check
from hl.data import load, write
from renew import verify
from safetensors.torch import load_file
from sensors4654.train import batch
from sensors5562 import join, path, rare_crop, read
from sensors5562.models import CLASSES, MENUS, build, columns, logits
from sensors5562.router import assess, average, choose, options, quality, report, update
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

STAGES = {
    63: ["63-detail"],
    64: ["64-drop"],
    65: ["65-context"],
    66: ["66-als"],
    67: ["67-bands"],
    68: ["68-shape"],
    69: ["69-shift", "69-flood"],
}
PARENTS = {
    "63-detail": ("urban", "56-rare"),
    "64-drop": ("urban", "55-swin"),
    "65-context": ("urban", "47-rare"),
    "66-als": ("forest", "32-als"),
    "67-bands": ("spectra", "50-jitter"),
    "68-shape": ("hyper", "50-control"),
    "69-shift": ("change", "42-siamese"),
    "69-flood": ("change", "60-early"),
}


def previous(bank):
    return bank.parents[2] / "sensors5562-v1/55-56-57-58-59-60-61-62"


def parent(n):
    return PARENTS[n][1] if n in PARENTS else n


def file(bank, out, n):
    prev = previous(bank)
    return (
        out / n / "best.safetensors"
        if n in PARENTS
        else path(prev / "data", prev / "runs", n)
    )


def prepare(bank, source, deadline, tasks):
    if tasks != list(range(63, 71)) or torch.cuda.is_available():
        raise ValueError("Use CPU with tasks 63 through 70")
    bank.mkdir(parents=True, exist_ok=True)
    prev = previous(bank)
    assets = {}

    def pin(p, sha):
        check(deadline)
        if digest(p) != sha:
            raise ValueError("Changed input " + str(p))
        assets[p.relative_to(bank.parents[2]).as_posix()] = sha

    manifest = prev / "data/ready.json"
    registry = prev / "runs/router-v16.json"
    reg = load(registry)
    if (
        reg["version"] != 16
        or not reg["private"]
        or "62" not in load(prev / "runs/summary.json")
    ):
        raise ValueError("Complete private Sensors55-62 first")
    for p in (manifest, registry):
        pin(p, digest(p))
    for name, sha in load(manifest)["assets"].items():
        pin(bank.parents[2] / name, sha)
    for n, sha in reg["sha"].items():
        pin(file(bank, None, n), sha)
    if not {v[1] for v in PARENTS.values()} <= reg["sha"].keys():
        raise ValueError("Missing parent")
    splits = {}
    for g in [*MENUS, "flood"]:
        check(deadline)
        _, y, domains = read(
            prev / "data",
            "change" if g == "flood" else g,
            "calibration" if g == "flood" else "validation",
        )
        ids = [i for i, t in enumerate(y) if (t != 255).any()]
        if len(ids) < 2 or len(y) != len(domains):
            raise ValueError("Missing calibration data " + g)
        perm = torch.randperm(
            len(ids), generator=torch.Generator().manual_seed(170)
        ).tolist()
        splits[g] = [ids[i] for i in perm]
    write(
        bank / "ready.json",
        {
            "tasks": tasks,
            "source": source,
            "private": True,
            "assets": assets,
            "splits": splits,
        },
    )
    print("Ready for Sensors63-70", flush=True)


def expert(bank, out, n, device, sha):
    p = file(bank, out, n)
    if digest(p) != sha[n]:
        raise ValueError("Modified weights " + n)
    net = build(parent(n))
    net.load_state_dict(load_file(str(p)))
    return net.to(device).eval()


def train(bank, out, n, device, end):
    g, base = PARENTS[n]
    src = previous(bank) / "data"
    reg = load(previous(bank) / "runs/router-v16.json")
    folder = out / n
    epochs = {"urban": 4, "change": 8}.get(g, 10)
    cfg = {
        "seed": 170,
        "batch": 2 if g == "urban" else 4 if g == "change" else 256,
        "task": n,
        "epochs": epochs,
        "lr": 0.00006 if g in ("urban", "change") else 0.0004,
        "parent": reg["sha"][base],
    }
    if (folder / "result.json").exists():
        if load(folder / "fit.json")["config"] != cfg:
            raise ValueError("Changed configuration")
        return verify(folder)
    data = read(src, g, "train")
    flood = n == "69-flood"
    if flood:
        data = join(data, read(src, g, "adapt"))
    x, y, _ = data
    val = read(src, g, "calibration" if flood else "validation")
    w = weights(y, CLASSES[g]).to(device)

    def loss(net, ids):
        a = batch(x, ids, g, device)
        t = y[ids].to(device).long()
        if a.ndim == 4 and torch.rand(()) < 0.5:
            a, t = a.flip(-1), t.flip(-1)
        if n == "63-detail" and torch.rand(()) < 0.45:
            a, t = rare_crop(a, t, w)
        if n == "64-drop" and torch.rand(()) < 0.4:
            a[:, 3] = 0
        if n == "65-context" and torch.rand(()) < 0.5:
            a = F.interpolate(
                F.avg_pool2d(a, 2),
                size=t.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        if g == "forest":
            a[:, 3:8] += torch.randn_like(a[:, 3:8]) * 0.015
        if g in ("spectra", "hyper"):
            a = a * (1 + 0.025 * torch.randn_like(a))
            if torch.rand(()) < 0.5:
                start = int(torch.randint(0, 61, ()))
                a[:, start : start + 4] = 0
                if g == "spectra":
                    a[:, 64 + start : 68 + start] = 0
        if g == "change" and torch.rand(()) < 0.5:
            a[:, 3:6] = F.pad(a[:, 3:6], (1, 0, 0, 0), mode="replicate")[..., :-1]
        z = logits(net, base, a)
        valid = t != 255
        if not valid.any():
            return z.sum() * 0
        ce = F.cross_entropy(z, t, weight=w, ignore_index=255)
        if g == "urban":
            ce += 0.3 * F.cross_entropy(z, t, ignore_index=255)
        if g == "change":
            p = z.softmax(1)[:, 1] * valid
            ce += 1 - (2 * (p * (t == 1)).sum() + 1) / (p.sum() + (t == 1).sum() + 1)
        return ce

    def evaluate(net, part):
        return assess(g, {base: net}, val, device, end)["scores"][base]

    torch.manual_seed(170)
    return fit(
        folder,
        cfg,
        lambda: expert(bank, out, base, "cpu", reg["sha"]),
        device,
        end,
        len(x),
        loss,
        evaluate,
    )


def candidates(g, reg):
    old = set(MENUS[g]) | set(reg["v15"][g])
    if g == "change":
        old.add("60-early")
    new = [k for k, (group, _) in PARENTS.items() if group == g]
    names = sorted(old | set(new))
    return {
        "+".join(combo): combo for size in (1, 2) for combo in combinations(names, size)
    }


def select(search, confirm):
    # Select one challenger on the first half. Never re-rank using the second.
    key = max(search, key=lambda k: quality(search[k]) - 0.001 * k.count("+"))
    if key == "V16":
        return key
    for scores in (search, confirm):
        a, b = scores["V16"], scores[key]
        if b["score"] <= a["score"] or any(
            b["domains"][k] < v for k, v in a["domains"].items()
        ):
            return "V16"
        if any(
            n and v < u
            for n, u, v in zip(
                a["support"], a["per_class"], b["per_class"], strict=True
            )
        ):
            return "V16"
    return key


def members(action, g, x, reg, available):
    if action == "V16":
        return [options(g)[key] for key in choose(g, reg["groups"][g], x, available)]
    names = tuple(reg["v15"][g]) if action == "V15" else tuple(action.split("+"))
    if not 1 <= len(names) <= 3 or any(
        not set(columns(parent(n))) <= set(available) for n in names
    ):
        return members("V16", g, x, reg, available)
    return [names] * len(x)


def context(g, flood):
    if flood and g != "change":
        raise ValueError("Only change accepts a flood context")
    return "flood" if flood else g


@torch.inference_mode()
def route(bank, out, g, x, available, device="cpu", *, flood=False):
    reg = load(out / "router-v17.json")
    if reg["version"] != 17 or not reg["private"]:
        raise ValueError("Expected private V17")
    a = x.to(device).float() / (255 if g == "urban" else 1)
    action = reg["choices"][context(g, flood)]
    choices = members(action, g, a, reg, available)
    pred = torch.empty((len(a), *a.shape[2:]), device=device, dtype=torch.long)
    conf = torch.empty_like(pred, dtype=torch.float)
    for names in set(choices):
        ids = [i for i, r in enumerate(choices) if r == names]
        ps = [
            logits(expert(bank, out, n, device, reg["sha"]), parent(n), a[ids]).softmax(
                1
            )
            for n in names
        ]
        conf[ids], pred[ids] = torch.stack(ps).mean(0).max(1)
    return choices, pred, conf


@torch.inference_mode()
def panel(bank, out, g, data, reg, device, end, action=None, indices=None):
    x, y, domains = data
    tuning = action is None
    ids = torch.arange(len(y)) if indices is None else torch.tensor(indices)
    menu = candidates(g, reg)
    keys = ["V16", "V15", *menu] if tuning else ["V16", "V15", "V17"]
    names = set(MENUS[g]) | set(reg["v15"][g])
    if tuning:
        names.update(n for combo in menu.values() for n in combo)
    elif action not in ("V15", "V16"):
        names.update(action.split("+"))
    nets = {n: expert(bank, out, n, device, reg["sha"]) for n in sorted(names)}
    cms = {k: {} for k in keys}
    counts = Counter()
    losses = improved = ignored = 0
    for i in ids.split(2 if x.ndim == 4 else 1024):
        check(end)
        a = batch(x, i, g, device)
        ps = {n: logits(net, parent(n), a).softmax(1) for n, net in nets.items()}
        if not all(torch.isfinite(p).all() for p in ps.values()):
            raise ValueError("Nonfinite policy probability")
        truth = y[i]
        region = [domains[j] for j in i.tolist()]
        for key in keys:
            picks = members(
                action if key == "V17" else key, g, a, reg, range(a.shape[1])
            )
            pred = torch.empty_like(truth, dtype=torch.long)
            for combo in set(picks):
                mask = torch.tensor([m == combo for m in picks])
                pred[mask] = average(ps, combo).argmax(1).cpu()[mask]
            update(cms[key], truth, pred, region, CLASSES[g])
            if key == "V16":
                control = pred
            if key == "V17":
                counts.update("+".join(m) for m in picks)
                valid = truth != 255
                delta = ((pred == truth).long() - (control == truth).long()) * valid
                d = delta.reshape(len(i), -1).sum(1)
                losses += int((d < 0).sum())
                improved += int((d > 0).sum())
                ignored += int((~valid.reshape(len(i), -1).any(1)).sum())
    scores = {k: report(cm, g) for k, cm in cms.items()}
    if tuning:
        return scores
    a, b = scores["V16"], scores["V17"]
    return {
        "scores": scores,
        "routes": dict(counts),
        "total": len(y),
        "worse": losses,
        "better": improved,
        "unsupported": ignored,
        "class_regressions": [
            i
            for i, (u, v, n) in enumerate(
                zip(a["per_class"], b["per_class"], a["support"], strict=True)
            )
            if n and v < u
        ],
        "domain_regressions": [
            k for k, v in a["domains"].items() if b["domains"][k] < v
        ],
    }


def benchmark(bank, out, device, end):
    prev = previous(bank)
    src = prev / "data"
    reg = load(prev / "runs/router-v16.json")
    reg.update(version=17, choices={})
    for n in PARENTS:
        reg["sha"][n] = load(out / n / "fit.json")["sha"]
    for ctx, ids in load(bank / "ready.json")["splits"].items():
        check(end)
        dst = out / f"{ctx}-choice.json"
        g = "change" if ctx == "flood" else ctx
        if not dst.exists():
            data = read(src, g, "calibration" if ctx == "flood" else "validation")
            splits = []
            for j in (0, 1):
                part = out / f"{ctx}-calibration-{j}.json"
                if not part.exists():
                    write(
                        part,
                        panel(bank, out, g, data, reg, device, end, indices=ids[j::2]),
                    )
                splits.append(load(part))
            write(dst, {"action": select(*splits)})
            del data
        reg["choices"][ctx] = load(dst)["action"]
    dst = out / "router-v17.json"
    if dst.exists() and load(dst) != reg:
        raise ValueError("Changed policy")
    write(dst, reg)
    reports = {}
    for g in MENUS:
        parts = ["test"]
        if g in ("world", "urban"):
            parts += ["external", "fresh", "locked"]
        if g == "change":
            parts += ["locked"]
        for part in parts:
            check(end)
            name = g + "-" + part
            dst = out / (name + ".json")
            if not dst.exists():
                action = reg["choices"][context(g, g == "change" and part == "locked")]
                write(
                    dst,
                    panel(bank, out, g, read(src, g, part), reg, device, end, action),
                )
            reports[name] = load(dst)
            write(out / "benchmark.json", reports)
            print(name, reports[name]["scores"]["V17"]["score"], flush=True)
    return {"choices": reg["choices"], "panels": reports}


def trial(bank, out, task, device, deadline):
    if task == 70:
        return benchmark(bank, out, device, deadline), {}
    results, files = {}, {}
    for n in STAGES[task]:
        check(deadline)
        print(n, flush=True)
        results[n], files[n] = train(bank, out, n, device, deadline)
    return {"validation": results}, files
