"""Private paired-resolution continuation on the original prepared grids."""

import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import renew
import torch
import torchvision
from frontier import fit
from hl.checkpoint import Pause, check
from hl.data import load, write
from renew711 import architecture, focus
from renew1217.router import predictions
from safetensors.torch import load_file
from torch.nn import functional as F
from torchvision.ops import box_iou
from vehicle_e2e import run as e2e

from openaerialai.tracks.prepare import digest

TASKS = {
    "person18": ("parking", "people", "person12", 0, "renew711-data"),
    "tiny19": ("songdo", "small", "tiny13", 3, "renew-data"),
}
SCALES = (1, 2, 4)


def degrade(x, factor):
    if factor == 1:
        return x
    h, w = x.shape[-2:]
    low = F.interpolate(x.float(), size=(h // factor, w // factor), mode="area")
    return F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False).to(
        x.dtype
    )


def audit(rows, pred, labels):
    # Each ground truth can be claimed once. Retain image IDs locally for paired checks.
    ap = renew.ap50(rows, pred, False)
    values = list(ap["per_class"].values())[: len(labels)]
    result = {}
    for k, label in enumerate(labels, 1):
        hits, clean, tp, fp, total = [], [], 0, 0, 0
        for i, (row, p) in enumerate(zip(rows, pred, strict=True)):
            gt = [b[1:] for b in row["boxes"] if b[0] == k]
            total += len(gt)
            boxes = [
                b
                for s, c, b in sorted(
                    zip(p["scores"], p["labels"], p["boxes"], strict=True),
                    key=lambda t: -t[0],
                )
                if s >= 0.5 and c == k
            ]
            matched = 0
            if boxes and gt:
                overlaps = box_iou(torch.Tensor(boxes), torch.Tensor(gt))
                for v in overlaps:
                    if v.max() >= 0.5:
                        matched += 1
                        overlaps[:, v.argmax()] = -1
            tp += matched
            fp += len(boxes) - matched
            if matched:
                hits.append(i)
                if matched == len(gt) == len(boxes):
                    clean.append(i)
        result[label] = {
            "ap": values[k - 1],
            "hits": hits,
            "clean": clean,
            "tp": tp,
            "fp": fp,
            "support": total,
        }
    return {"frames": len(rows), "AP50": ap["mean"], "classes": result}


def paired(old, new):
    if old["frames"] != new["frames"] or old["classes"].keys() != new["classes"].keys():
        raise ValueError("Unmatched frames or labels")
    issues = ["AP50"] if new["AP50"] < old["AP50"] else []
    changes = {}
    for label, a in old["classes"].items():
        b = new["classes"][label]
        if a["support"] != b["support"]:
            raise ValueError("Unmatched ground truth")
        changes[label] = {}
        for key in ("hits", "clean"):
            lost = len(set(a[key]) - set(b[key]))
            gained = len(set(b[key]) - set(a[key]))
            changes[label][key] = {"lost": lost, "gained": gained}
            if lost:
                issues.append(label + "/" + key)
        if (
            not a["support"]
            or b["ap"] < a["ap"]
            or b["tp"] < a["tp"]
            or b["fp"] > a["fp"]
        ):
            issues.append(label + "/counts_or_AP")
    return {"changes": changes, "review": issues}


def inputs(task):
    _domain, _base, parent, _label, folder = TASKS[task]
    bank = e2e.unique(folder + "/ready.json")
    path = e2e.unique("renew1217/" + parent + "/fit.json") / "best.safetensors"
    return bank, path


def worker(task, out, deadline):
    domain, base, _parent, label, _ = TASKS[task]
    bank, path = inputs(task)
    folder = out / task
    folder.mkdir(exist_ok=True)
    device = torch.device("cuda:0")
    labels = renew.LABELS[domain]
    data = renew.read(bank, domain, "train")
    positives = [
        i for i, r in enumerate(data[1]) if any(b[0] == label + 1 for b in r["boxes"])
    ]
    if not positives:
        raise ValueError("No positives")

    def build():
        net = torch.nn.ModuleDict({domain: architecture(base)})
        net.load_state_dict(load_file(str(path)), strict=True)
        return net

    def loss(nets, ids):
        images, targets = [], []
        for i in ids.tolist():
            if torch.rand(()).item() < 0.35:
                i = positives[int(torch.randint(len(positives), ()))]
            x, y = renew.batch(data, torch.tensor([i]), device)
            im, target = x[0], y[0]
            draw = torch.rand(()).item()
            if draw < 0.25:
                im, target = focus(im, target, label)
            elif draw < 0.6:
                im = degrade(x, 2 if draw < 0.5 else 4)[0]
            images.append(im)
            targets.append(target)
        return sum(nets[domain](images, targets).values())

    def evaluate(net, part):
        x, rows = renew.read(bank, domain, part)
        results = {}

        def measure(model, factor):
            pred = []
            for batch in x.split(16):
                pred.extend(
                    predictions(model[domain], degrade(batch, factor), device, deadline)
                )
            return audit(rows, pred, labels)

        for factor in SCALES:
            check(deadline)
            cache = folder / f"parent-{part}-{factor}.json"
            if not cache.exists():
                write(cache, measure(build().to(device).eval(), factor))
            old = load(cache)
            new = measure(net, factor)
            results[str(factor)] = dict(parent=old, candidate=new, **paired(old, new))
        # Prefer retention, then maximize the weakest AP change across scales/classes.
        worst_loss = max(
            delta[key]["lost"] / max(1, len(r["parent"]["classes"][label][key]))
            for r in results.values()
            for label, delta in r["changes"].items()
            for key in ("hits", "clean")
        )
        flagged = any(r["review"] for r in results.values())
        gains = [
            r["candidate"]["classes"][k]["ap"] - a["ap"]
            for r in results.values()
            for k, a in r["parent"]["classes"].items()
            if a["support"]
        ]
        return {
            "score": min(gains) - 3 * flagged - worst_loss,
            "worst_retention_loss": worst_loss,
            "scales": results,
            "world_rank": None,
            "decision": "hold" if flagged else "independent_review",
        }

    torch.manual_seed(42)
    cfg = {
        "task": task,
        "parent": digest(path),
        "seed": 42,
        "epochs": 4,
        "batch": 2,
        "lr": 0.000035,
    }
    fit(folder, cfg, build, device, deadline, len(data[1]), loss, evaluate)


def run(source, minutes, resume):
    deadline = time.monotonic() + minutes * 60
    marker = e2e.WORK / "pause-renew1819"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    if torch.cuda.device_count() != 2 or not all(
        "T4" in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise RuntimeError("Select dual T4")
    identity = {
        "source": source,
        "torch": str(torch.__version__),
        "vision": str(torchvision.__version__),
    }
    for task in TASKS:
        bank, path = inputs(task)
        if digest(path) != load(path.parent / "fit.json")["sha"]:
            raise ValueError(task)
        for name, sha in load(bank / "ready.json")["assets"].items():
            check(deadline)
            if digest(bank / name) != sha:
                raise ValueError(name)
        identity[task] = [digest(path), digest(bank / "ready.json")]
    out = e2e.workspace("renew1819", identity, resume)

    def launch(pair):
        i, task = pair
        rc = subprocess.run(
            [sys.executable, "-m", "renew1819", task, str(out), str(deadline)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
            start_new_session=True,
            check=False,
        ).returncode
        if rc not in (0, 75):
            marker.touch()
        return rc

    with ThreadPoolExecutor(2) as pool:
        codes = list(pool.map(launch, enumerate(TASKS)))
    if any(c not in (0, 75) for c in codes):
        raise RuntimeError(str(codes))
    if 75 in codes:
        raise Pause()
    reports, weights = {}, {}
    for name in TASKS:
        reports[name], weights[name] = renew.verify(out / name)
        print(name, reports[name]["decision"], flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", reports)


if __name__ == "__main__":
    try:
        worker(sys.argv[1], Path(sys.argv[2]), float(sys.argv[3]))
    except Pause:
        sys.exit(75)
