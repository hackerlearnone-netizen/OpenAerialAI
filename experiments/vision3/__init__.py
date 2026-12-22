"""Private Vision3 queues. Each lane owns separate model directories."""

import gc

import numpy as np
import torch
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from hl.seg import confusion, metrics
from maps.data import OBJECTS
from maps.models import training
from safetensors.torch import load_file
from sensors02.training import atomic
from sensors913 import snapshot

from openaerialai.tracks.prepare import digest

from .data import prepare as prepare
from .models import build, dense_loss

LANES = (
    (
        ("drone", "native"),
        ("change", "early"),
        ("fusion", "sar"),
        ("change", "difference"),
        ("fusion", "gated"),
    ),
    (("drone", "tiny"), ("fusion", "optical"), ("change", "siamese"), ("fusion", "early")),
)


def ap50(rows, pred, small):
    """One-to-one, score-ordered matching with larger objects ignored for the small slice."""
    from torchvision.ops import box_area, box_iou

    hits = [[] for _ in OBJECTS]
    counts = np.zeros(len(OBJECTS), int)
    for row, d in zip(rows, pred, strict=True):
        gt = torch.tensor(row["boxes"], dtype=torch.float32).reshape(-1, 5)
        boxes = torch.tensor(d["boxes"], dtype=torch.float32).reshape(-1, 4)
        overlaps = box_iou(boxes, gt[:, 1:]).numpy()
        valid = (box_area(gt[:, 1:]) < 1024).numpy() if small else np.ones(len(gt), bool)
        labels = gt[:, 0].long().numpy()
        counts += np.bincount(labels[valid], minlength=11)[1:]
        used = np.zeros(len(gt), bool)
        areas = box_area(boxes).numpy()
        for j in np.argsort(-np.array(d["scores"]), kind="stable"):
            k = d["labels"][j]
            match = (labels == k) & (overlaps[j] >= 0.5) & ~used
            candidates = np.flatnonzero(match & valid)
            if len(candidates):
                used[candidates[overlaps[j, candidates].argmax()]] = True
                good = True
            elif small and (areas[j] >= 1024 or (match & ~valid).any()):
                continue
            else:
                good = False
            hits[k - 1].append((d["scores"][j], good))
    per = {}
    for name, items, n in zip(OBJECTS, hits, counts):
        if not n:
            per[name] = None
            continue
        items.sort(key=lambda v: -v[0])
        tp = np.cumsum([v for _, v in items])
        p = tp / np.arange(1, len(tp) + 1)
        envelope = np.maximum.accumulate(np.r_[p, 0.0][::-1])[::-1]
        per[name] = float(envelope[np.searchsorted(tp / n, np.linspace(0, 1, 101))].mean())
    if not counts.sum():
        raise ValueError("No eligible targets")
    return dict(
        mean=float(np.mean([v for v in per.values() if v is not None])),
        per_class=per,
        counts=counts.tolist(),
    )


def batch(data, ids, task, device, augment):
    x = data["x"][ids].to(device).float()
    if task != "fusion":
        x = x / 255.0
    flip = augment and torch.rand(()).item() < 0.5
    if flip:
        x = x.flip(-1)
    if task == "drone":
        targets = []
        for i in ids.tolist():
            a = torch.tensor(data["rows"][i]["boxes"], device=device, dtype=torch.float32).reshape(-1, 5)
            b = a[:, 1:].contiguous()
            if flip:
                b[:, [0, 2]] = x.shape[-1] - b[:, [2, 0]]
            targets.append(dict(boxes=b, labels=a[:, 0].long()))
        return x, targets
    y = data["y"][ids].to(device).long()
    return x, y.flip(-1) if flip else y


@torch.no_grad()
def evaluate(net, data, task, device, deadline, folder=None):
    net.eval()
    pred = []
    cm = torch.zeros(2, 2, dtype=torch.long, device=device)
    for ids in torch.arange(len(data["x"])).split(2 if task == "drone" else 4):
        check(deadline)
        x, y = batch(data, ids, task, device, False)
        if task == "drone":
            pred.extend([{k: t.cpu().tolist() for k, t in row.items()} for row in net(x)])
        else:
            z = net(x).argmax(1)
            cm += confusion(z, y, 2)
            if folder:
                pred.append(z.byte().cpu())
    if task == "drone":
        if folder:
            write(folder / "boxes.json", pred)
        return dict(small_AP50=ap50(data["rows"], pred, True), AP50=ap50(data["rows"], pred, False))
    if folder:
        atomic(dict(mask=torch.cat(pred)), folder / "masks.safetensors")
    report = metrics(cm, ["negative", "positive"])
    if report["iou"]["positive"] is None:
        raise ValueError("Missing positive label")
    tp = cm[1, 1].item()
    report["positive_f1"] = 2 * tp / max(1, int(cm[1].sum() + cm[:, 1].sum()))
    return report


def get(bank, task, split):
    key = f"{task}-{split}"
    return dict(load_file(str(bank / (key + ".safetensors"))), rows=load(bank / (key + ".json"))["rows"])


def trial(bank, folder, task, kind, device, deadline):
    det = task == "drone"
    cfg = dict(
        task=task,
        kind=kind,
        seed=42,
        batch=2 if det else 4,
        epochs=3 if det else 12,
        lr=5e-5 if det else 0.0008,
    )
    torch.manual_seed(cfg["seed"])
    net = build(bank, task, kind).to(device)
    best = folder / "best.safetensors"
    meta = folder / "fit.json"
    if not meta.exists():
        data = get(bank, task, "train")
        val = get(bank, task, "validation")
        opt = torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad], lr=cfg["lr"], foreach=False
        )
        resume = folder / "resume.pt"
        epoch = (
            torch.load(resume, map_location="cpu", weights_only=True)["epoch"] if resume.exists() else 0
        )

        def step(ids):
            training(net)
            x, y = batch(data, ids.cpu(), task, device, True)
            if det:
                return sum(net(x, y).values())
            return dense_loss(net(x), y)

        def validate():
            nonlocal epoch
            report = evaluate(net, val, task, device, deadline)
            score = report["small_AP50"]["mean"] if det else report["iou"]["positive"]
            epoch += 1
            path = folder / f"epoch-{epoch:02d}.safetensors"
            snapshot(net, path)
            write(path.with_suffix(".json"), dict(sha=digest(path), validation=report))
            print(task, kind, epoch, score, flush=True)
            return score

        fit = train(
            net,
            opt,
            folder,
            deadline,
            config=cfg,
            count=len(data["x"]),
            device=device,
            loss_fn=step,
            validate=validate,
            maximize=True,
        )
        snapshot(net, best)
        write(meta, dict(**fit, config=cfg, sha=digest(best)))
        resume.unlink(missing_ok=True)
        del data, val, opt
    else:
        fit = load(meta)
        if fit["config"] != cfg or digest(best) != fit["sha"]:
            raise ValueError("Changed fit")
        net.load_state_dict(load_file(str(best)))
    test = evaluate(net, get(bank, task, "test"), task, device, deadline, folder)
    pred = folder / ("boxes.json" if det else "masks.safetensors")
    write(
        folder / "result.json",
        dict(test=test, epoch=fit["epoch"], score=fit["score"], prediction=pred.name, sha=digest(pred)),
    )


def verify(folder):
    row = load(folder / "result.json")
    fit = load(folder / "fit.json")
    if digest(folder / row["prediction"]) != row["sha"]:
        raise ValueError("Changed predictions")
    weights = {"best.safetensors": fit["sha"]}
    for i in range(1, fit["config"]["epochs"] + 1):
        name = f"epoch-{i:02d}"
        weights[name + ".safetensors"] = load(folder / (name + ".json"))["sha"]
    for name, sha in weights.items():
        if digest(folder / name) != sha:
            raise ValueError("Changed weights " + str(folder / name))
    return row, weights


def execute(bank, out, lane, device, deadline):
    queue = LANES[lane]
    progress = out / f"lane{lane}.json"
    try:
        for i, (task, kind) in enumerate(queue):
            check(deadline)
            folder = out / task / kind
            folder.mkdir(parents=True, exist_ok=True)
            write(progress, dict(done=i, total=len(queue), complete=False, current=[task, kind]))
            if not (folder / "result.json").exists():
                print("Lane", lane, task, kind, flush=True)
                trial(bank, folder, task, kind, device, deadline)
                gc.collect()
                torch.cuda.empty_cache()
            verify(folder)
        write(progress, dict(done=len(queue), total=len(queue), complete=True))
    except Pause:
        print("Paused lane", lane, flush=True)


def summarize(out):
    summary = {}
    weights = {}
    for queue in LANES:
        for task, kind in queue:
            row, index = verify(out / task / kind)
            summary.setdefault(task, {})[kind] = row
            weights.update({f"{task}/{kind}/{k}": v for k, v in index.items()})
    for task, rows in summary.items():
        selected = max(rows, key=lambda k: rows[k]["score"])
        print(task, "validation choice", selected, rows[selected]["test"], flush=True)
        rows["selected"] = selected
    fusion = summary["fusion"]

    def iou(k):
        return fusion[k]["test"]["iou"]["positive"]

    control = max(["sar", "optical"], key=lambda k: fusion[k]["score"])
    mixed = max(["early", "gated"], key=lambda k: fusion[k]["score"])
    fusion["comparison"] = dict(control=control, mixed=mixed, delta_iou=iou(mixed) - iou(control))
    write(out / "weights.json", weights)
    write(out / "summary.json", summary)
