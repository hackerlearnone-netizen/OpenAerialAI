"""Sensors55–62 Colab runner."""

import torch
from frontier import fit
from frontier.sensors import weights
from hl.checkpoint import check
from hl.data import load, write
from renew import verify
from safetensors.torch import load_file
from sensors4654.train import batch
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

from .data import old_path, prior, read
from .data import prepare as prepare
from .models import CLASSES, GROUP, MENUS, NEW, STAGES, build, logits
from .router import assess, average, calibrate, choose, options, probabilities


def path(bank, out, n):
    return out / n / "best.safetensors" if n in NEW else old_path(bank, n)


def model(bank, out, n, device, expected=None):
    p = path(bank, out, n)
    if expected is not None and digest(p) != expected[n]:
        raise ValueError("Changed expert " + n)
    net = build(n)
    net.load_state_dict(load_file(str(p)))
    return net.to(device).eval()


def init(bank, out, n):
    net = build(n, bank / (n + ".pth") if n.startswith("55-") else None)
    parent = {
        "56-rare": "55-swin",
        "57-fusion": "39-all",
        "60-adapt": "42-siamese",
    }.get(n)
    if parent:
        net.load_state_dict(load_file(str(path(bank, out, parent))))
    return net


def join(a, b):
    return torch.cat([a[0], b[0]]), torch.cat([a[1], b[1]]), a[2] + b[2]


def rare_crop(a, b, w):
    # Pick a present foreground class first, so tiny regions can supply the center.
    h, width = b.shape[-2:]
    size = min(h, width) // 2
    images, targets = [], []
    for image, mask in zip(a, b, strict=True):
        counts = torch.bincount(mask.flatten(), minlength=len(w))[: len(w)]
        probs = w * (counts > 0)
        probs[0] = 0
        if probs.sum() > 0:
            label = torch.multinomial(probs, 1)
            pixels = torch.nonzero(mask == label)
            row, col = pixels[int(torch.randint(len(pixels), ()))].tolist()
        else:
            row, col = h // 2, width // 2
        top = max(0, min(h - size, row - int(torch.randint(size, ()))))
        left = max(0, min(width - size, col - int(torch.randint(size, ()))))
        images.append(image[:, top : top + size, left : left + size])
        targets.append(mask[top : top + size, left : left + size])
    return torch.stack(images), torch.stack(targets)


def train(bank, out, n, device, deadline):
    group = GROUP[n]
    k = CLASSES[group]
    folder = out / n
    dense = group in ("urban", "world", "change")
    cfg = {
        "task": n,
        "data": digest(bank / "ready.json"),
        "seed": 42,
        "batch": 2 if group == "urban" else 4 if dense else 256,
        "epochs": {
            "urban": 5,
            "world": 10,
            "forest": 18,
            "spectra": 15,
            "hyper": 15,
            "change": 20,
        }[group],
        "lr": 0.00015
        if n in ("56-rare", "57-fusion", "60-adapt")
        else 0.0005
        if dense
        else 0.002,
    }
    if n == "56-rare":
        cfg["parent"] = digest(path(bank, out, "55-swin"))
    if (folder / "result.json").exists():
        if load(folder / "fit.json")["config"] != cfg:
            raise ValueError("Changed configuration")
        return verify(folder)
    data = read(bank, group, "train")
    if group == "world":
        data = join(data, read(bank, group, "expand"))
    if n == "60-adapt":
        data = join(data, read(bank, group, "adapt"))
    x, y, _ = data
    validation = read(bank, group, "validation")
    w = weights(y, k).to(device)
    if n == "56-rare":
        present = torch.stack(
            [torch.bincount(a.flatten().long(), minlength=k)[:k] > 0 for a in y]
        )
        sampler = (
            (present * (len(y) / present.sum(0).clamp_min(1)).sqrt())
            .amax(1)
            .clamp(1, 12)
        )

    def loss(net, ids):
        if n == "56-rare" and torch.rand(()) < 0.6:
            ids = torch.multinomial(sampler, len(ids), replacement=True)
        a = batch(x, ids, group, device)
        b = y[ids].to(device).long()
        if dense and torch.rand(()) < 0.5:
            a, b = a.flip(-1), b.flip(-1)
        if n == "56-rare":
            if torch.rand(()) < 0.5:
                a, b = rare_crop(a, b, w)
            size = (320, 416, 512)[int(torch.randint(3, ()))]
            a = F.interpolate(a, (size, size), mode="bilinear", align_corners=False)
            b = F.interpolate(b[:, None].float(), (size, size), mode="nearest")[
                :, 0
            ].long()
        if n.startswith("59-"):
            a = a + 0.01 * torch.randn_like(a)
        pred = logits(net, n, a)
        mask = b != 255
        if not mask.any():
            return pred.sum() * 0
        ce = F.cross_entropy(pred, b, weight=w, ignore_index=255)
        if not dense:
            return ce
        truth = F.one_hot(b.masked_fill(~mask, 0), k).movedim(-1, 1) * mask[:, None]
        probs = pred.softmax(1) * mask[:, None]
        count = truth.sum((0, 2, 3))
        dice = (2 * (truth * probs).sum((0, 2, 3)) + 1) / (
            count + probs.sum((0, 2, 3)) + 1
        )
        return ce + (0.95 if n == "56-rare" else 0.5) * (1 - dice[count > 0].mean())

    def validation_only(net, part):
        return assess(group, {n: net}, validation, device, deadline)["scores"][n]

    torch.manual_seed(42)
    return fit(
        folder,
        cfg,
        lambda: init(bank, out, n),
        device,
        deadline,
        len(x),
        loss,
        validation_only,
    )


def lock(bank, out, device, deadline):
    v15 = load(prior(bank) / "runs/router-v15.json")["groups"]
    registry = {"version": 16, "private": True, "groups": {}, "sha": {}, "v15": {}}
    for g, names in MENUS.items():
        check(deadline)
        reg = out / f"{g}-policy.json"
        if not reg.exists():
            nets = {n: model(bank, out, n, device) for n in names}
            data = read(bank, g, "validation")
            if g == "change":
                data = join(data, read(bank, g, "calibration"))
            write(reg, calibrate(g, nets, data, device, deadline))
            del nets, data
        registry["groups"][g] = load(reg)
        registry["v15"][g] = v15[g]["members"]
        keys = set(names) | set(v15[g]["members"])
        if g == "urban":
            keys.add("55-fcn")
        if g == "change":
            keys.add("60-early")
        for n in sorted(keys):
            registry["sha"][n] = digest(path(bank, out, n))
    dst = out / "router-v16.json"
    if dst.exists() and load(dst) != registry:
        raise ValueError("Changed locked policy")
    write(dst, registry)
    return registry["groups"]


FLOOR = 0.50


def target(scores, group):
    """All comparisons use the unrounded full-coverage score."""
    row = scores["V16"]
    a, b = scores["V15"]["score"], row["score"]
    singles = {
        k: r["score"] for k, r in scores.items() if k not in ("V15", "V16", "fixed")
    }
    leader = max(singles, key=singles.get)
    eligible = range(1 if group in ("urban", "change") else 0, len(row["per_class"]))
    missing = [i for i in eligible if not row["support"][i]]
    below = [i for i in eligible if row["support"][i] and row["per_class"][i] < FLOOR]
    domains = [d for d, v in row["domains"].items() if v < FLOOR]
    return {
        "metric": {
            "urban": "foreground_mIoU",
            "world": "mIoU",
            "change": "change_IoU",
        }.get(group, "macro_F1"),
        "minimum": FLOOR,
        "v15": a,
        "v16": b,
        "delta_pp": 100 * (b - a),
        "met": b >= FLOOR,
        "shortfall_pp": 100 * max(0, FLOOR - b),
        "regression": b < a,
        "best_single": leader,
        "best_single_score": singles[leader],
        "any_single_met": singles[leader] >= FLOOR,
        "below_domains": domains,
        "below_classes": below,
        "unsupported_classes": missing,
        "all_observed_met": b >= FLOOR and not below and not domains,
    }


def dashboard(reports):
    tests = {k: r["target"] for k, r in reports.items()}
    below = [k for k, v in tests.items() if not v["met"]]
    return {
        "minimum": FLOOR,
        "tests": tests,
        "passed": len(tests) - len(below),
        "total": len(tests),
        "all_panels_met": len(tests) == 13 and not below,
        "all_observed_met": len(tests) == 13
        and all(v["all_observed_met"] for v in tests.values()),
        "below": below,
        "routing_misses": [k for k in below if tests[k]["any_single_met"]],
        "no_passing_expert": [k for k in below if not tests[k]["any_single_met"]],
        "regressions": [k for k, v in tests.items() if v["regression"]],
    }


def benchmark(bank, out, device, deadline):
    reg = load(out / "router-v16.json")
    reports = {}
    for g, names in MENUS.items():
        parts = ["test"]
        if g in ("world", "urban"):
            parts += ["external", "fresh", "locked"]
        if g == "change":
            parts += ["locked"]
        keys = set(names) | set(reg["v15"][g])
        if g == "urban":
            keys.add("55-fcn")
        if g == "change":
            keys.add("60-early")
        for part in parts:
            check(deadline)
            key = g + "-" + part
            dst = out / (key + ".json")
            if not dst.exists():
                nets = {
                    n: model(bank, out, n, device, reg["sha"]) for n in sorted(keys)
                }
                result = assess(
                    g,
                    nets,
                    read(bank, g, part),
                    device,
                    deadline,
                    reg["groups"][g],
                    reg["v15"][g],
                )
                result["target"] = target(result["scores"], g)
                write(dst, result)
                del nets
            reports[key] = load(dst)
            write(out / "benchmark.json", reports)
            print(key, reports[key]["scores"]["V16"]["score"], flush=True)
    goals = dashboard(reports)
    write(out / "targets.json", goals)
    print(
        "V16 at 50% or higher",
        goals["passed"],
        "of",
        goals["total"],
        "below",
        goals["below"],
        flush=True,
    )
    return reports


@torch.inference_mode()
def route(bank, out, g, x, available, device="cpu"):
    """Return selected expert sets, labels and confidence in the input row order."""
    reg = load(out / "router-v16.json")
    if reg["version"] != 16 or not reg["private"]:
        raise ValueError("Invalid registry")
    x = x.to(device).float() / (255 if g == "urban" else 1)
    actions = choose(g, reg["groups"][g], x, available)
    y = torch.empty((len(x), *x.shape[2:]), device=device, dtype=torch.long)
    conf = torch.empty_like(y, dtype=torch.float)
    for key in sorted(set(actions)):
        rows = [j for j, a in enumerate(actions) if a == key]
        names = options(g)[key]
        nets = {n: model(bank, out, n, device, reg["sha"]) for n in names}
        p = average(probabilities(nets, x[rows]), names)
        conf[rows], y[rows] = p.max(1)
        del nets
    return actions, y, conf


def trial(bank, out, task, device, deadline):
    if task in STAGES:
        results, files = {}, {}
        for n in STAGES[task]:
            check(deadline)
            results[n], files[n] = train(bank, out, n, device, deadline)
        return {"validation": results}, files
    if task == 61:
        return lock(bank, out, device, deadline), {}
    if task == 62:
        return benchmark(bank, out, device, deadline), {}
    raise ValueError(task)
