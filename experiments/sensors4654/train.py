"""Validation-only fitting and event-blocked evaluation."""

import torch
from frontier import fit
from frontier.sensors import weights
from hl.checkpoint import check
from hl.data import load, write
from renew import verify
from safetensors.torch import load_file
from sensors3745 import metric
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

from .data import previous, read
from .models import BLEND, CLASSES, GROUP, LEGACY, SPECS, build, forward


def best(bank, out, name):
    if name in LEGACY:
        from sensors3745.data import prior

        task, key = LEGACY[name]
        return prior(bank).parent / "runs" / str(task) / key / "best.safetensors"
    base = previous(bank) / "runs" if name in SPECS else out
    p = base / name / "best.safetensors"
    if name not in SPECS and digest(p) != load(p.parent / "fit.json")["sha"]:
        raise ValueError(name)
    return p


def initialize(bank, out, name, cold=False):
    net = build(name, bank / "encoder.pth" if name == "46-resnet" else None)
    if cold:
        return net

    def start(module, parent):
        module.load_state_dict(load_file(str(best(bank, out, parent))))

    if name == "47-rare":
        start(net, "46-resnet")
    if name == "48-gate":
        start(net.opt, "39-optical")
        start(net.all_bands, "39-all")
    if name == "51-refine":
        start(net.pair, "42-siamese")
    if name == "50-jitter":
        start(net, "41-nm")
    return net


def restore(bank, out, name, device, folder=None):
    path = best(bank, out, name) if folder is None else folder / "best.safetensors"
    net = build(name)
    net.load_state_dict(load_file(str(path)))
    return net.to(device).eval()


def batch(x, ids, g, device):
    return x[ids].to(device).float() / (255 if g == "urban" else 1)


def subset(data, indices):
    x, y, domains = data
    return x[indices], y[indices], [domains[i] for i in indices]


def split(data, fold):
    labels = data[2]
    events = sorted(set(labels))
    if len(events) != 4:
        raise ValueError("Expected four training events")
    held = set(events[fold::2])
    return tuple(
        subset(data, [i for i, e in enumerate(labels) if (e in held) == flag])
        for flag in (False, True)
    )


def rank(report):
    values = list(report["domains"].values())
    return 0.5 * sum(values) / len(values) + 0.25 * min(values) + 0.25 * report["score"]


@torch.inference_mode()
def evaluate(nets, data, device, deadline, combine=True):
    g = GROUP[next(iter(nets))]
    k = CLASSES[g]
    x, y, domains = data
    keys = list(nets)
    if combine and len(nets) > 1:
        keys.append("mean")
    cms = {
        key: {d: torch.zeros(k, k, dtype=torch.long) for d in set(domains)}
        for key in keys
    }
    for ids in torch.arange(len(x)).split(3 if x.ndim == 4 else 4096):
        check(deadline)
        a = batch(x, ids, g, device)
        probs = {n: forward(net, n, a).softmax(1) for n, net in nets.items()}
        if "mean" in keys:
            probs["mean"] = torch.stack([probs[n] for n in BLEND[g]]).mean(0)
        b = y[ids].long()
        groups = {}
        for i, j in enumerate(ids.tolist()):
            groups.setdefault(domains[j], []).append(i)
        for key, p in probs.items():
            if not torch.isfinite(p).all():
                raise ValueError("Invalid scores")
            pred = p.argmax(1).cpu()
            for d, rows in groups.items():
                truth = b[rows]
                valid = truth != 255
                cms[key][d] += torch.bincount(
                    truth[valid] * k + pred[rows][valid], minlength=k * k
                ).view(k, k)
    results = {}
    for key, cm in cms.items():
        if any(not m.sum() for m in cm.values()):
            raise ValueError("Empty validation domain")
        kind = "spectra" if g == "hyper" else g
        full = metric(sum(cm.values()), kind)
        full["domains"] = {d: metric(m, kind)["score"] for d, m in sorted(cm.items())}
        full["domain_support"] = {d: m.sum(1).tolist() for d, m in sorted(cm.items())}
        results[key] = full
    return results


def train(bank, out, name, device, deadline, fold=None):
    g = GROUP[name]
    k = CLASSES[g]
    folder = out / name if fold is None else out / f"fold-{fold}" / name
    cfg = {
        "name": name,
        "fold": fold,
        "data": digest(bank / "ready.json"),
        "seed": 42,
        "batch": 3 if g in ("urban", "world", "change") else 256,
        "epochs": 8
        if fold is not None
        else {
            "urban": 5,
            "world": 10,
            "forest": 16,
            "spectra": 10,
            "hyper": 16,
            "change": 12,
        }[g],
        "lr": 0.00012
        if name in ("51-refine", "47-rare", "50-jitter") and fold is None
        else 0.0005
        if g in ("urban", "world", "change")
        else 0.002,
    }
    if (folder / "result.json").exists():
        if load(folder / "fit.json")["config"] != cfg:
            raise ValueError("Configuration mismatch")
        return verify(folder)
    training = read(bank, g, "train")
    if fold is not None:
        training = split(training, fold)[0]
    x, y, _ = training
    validation = read(bank, g, "validation")
    w = weights(y, k).to(device)
    if name == "47-rare":
        occur = torch.stack(
            [torch.bincount(mask.long().flatten(), minlength=k)[:k] > 0 for mask in y]
        )
        sample = (
            (occur * (len(y) / occur.sum(0).clamp_min(1)).sqrt()).amax(1).clamp(1, 10)
        )

    def loss(net, ids):
        if name == "47-rare" and torch.rand(()) < 0.5:
            ids = torch.multinomial(sample, len(ids), replacement=True)
        a = batch(x, ids, g, device)
        b = y[ids].long().to(device)
        if a.ndim == 4 and torch.rand(()) < 0.5:
            a, b = a.flip(-1), b.flip(-1)
        if name in ("50-jitter", "50-transfer"):
            a = a + 0.025 * torch.randn_like(a)
            i = int(torch.randint(a.shape[1] - 4, ()))
            a[:, i : i + 4] = 0
        logits = forward(net, name, a)
        valid = b != 255
        if not valid.any():
            return logits.sum() * 0
        ce = F.cross_entropy(logits, b, weight=w, ignore_index=255)
        if a.ndim == 2:
            return ce
        p = logits.softmax(1) * valid[:, None]
        t = F.one_hot(b.masked_fill(~valid, 0), k).movedim(-1, 1) * valid[:, None]
        n = t.sum((0, 2, 3))
        dice = (2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + n + 1)
        return ce + (0.95 if name == "47-rare" else 0.5) * (1 - dice[n > 0].mean())

    def report(net, part):
        return evaluate({name: net}, validation, device, deadline)[name]

    torch.manual_seed(42)
    return fit(
        folder,
        cfg,
        lambda: initialize(bank, out, name, fold is not None),
        device,
        deadline,
        len(x),
        loss,
        report,
    )


def cross_validate(bank, out, device, deadline, names):
    reports, files = {}, {}
    for fold in range(2):
        folder = out / f"fold-{fold}"
        files[str(fold)] = {}
        for name in names:
            check(deadline)
            _, files[str(fold)][name] = train(bank, out, name, device, deadline, fold)
        dst = folder / "held.json"
        if not dst.exists():
            nets = {n: restore(bank, out, n, device, folder / n) for n in names}
            _, held = split(read(bank, "change", "train"), fold)
            write(dst, evaluate(nets, held, device, deadline))
            del nets, held
        reports[str(fold)] = load(dst)
    return reports, files
