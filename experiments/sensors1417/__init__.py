"""Two independent T4 queues with per-epoch snapshots and recoverable active fits."""

import gc
from statistics import mean, stdev

import torch
from hl.checkpoint import Pause, check
from hl.data import load, write
from safetensors.torch import load_file
from sensors import inputs, metrics
from sensors02.training import atomic, predict
from sensors34 import SEEDS, verified
from sensors34.report import targets
from sensors68.models import classifier
from sensors913 import fit, snapshot
from sensors913.models import build as previous
from sensors913.router import timing

from openaerialai.tracks.prepare import digest, read

from .data import prepare as prepare
from .router import describe, route

KINDS = {
    "multi": ("tcn", "gru", "hybrid"),
    "pan": ("raw", "contrast", "dilated"),
    "lidar": ("point", "multiscale", "attention"),
    "sar": ("imagenet", "moco_probe", "moco"),
}


class Recurrent(torch.nn.Module):
    def __init__(self, n, hybrid):
        super().__init__()
        nn = torch.nn
        self.front = (
            nn.Sequential(nn.Conv1d(10, 48, 3, padding=1), nn.GELU()) if hybrid else nn.Identity()
        )
        self.gru = nn.GRU(48 if hybrid else 10, 64, batch_first=True, bidirectional=True)
        self.head = nn.Linear(128, n)

    def forward(self, x):
        z, _ = self.gru(self.front(x).transpose(1, 2).contiguous())
        return self.head(z.mean(1))


def build(bank, task, kind, seed, n):
    if task == "multi" and kind != "tcn":
        return Recurrent(n, kind == "hybrid")
    if task == "sar":
        net = classifier(bank, task, "imagenet" if kind == "imagenet" else "moco", n)
        if kind == "moco_probe":
            net[0].requires_grad_(False)
        return net
    net = previous(bank, task, kind, seed, n)
    if task == "pan":
        net.load_state_dict(load_file(str(bank / f"{seed}-{kind}.safetensors")))
    return net


def jobs():
    lanes = [[], []]
    for task, keys in KINDS.items():
        for i, seed in enumerate(SEEDS):
            for j, kind in enumerate(keys):
                lane = (i + j) % 2
                if task in ("pan", "multi"):
                    lane = 1 - lane
                lanes[lane].append((task, kind, seed))
    return lanes


def trial(bank, out, record, info, task, kind, seed, device, deadline):
    folder = out / str(seed) / task / kind
    folder.mkdir(parents=True, exist_ok=True)
    parent = task == "pan"
    cfg = dict(
        task=task,
        kind=kind,
        seed=seed,
        batch={"pan": 32, "lidar": 256, "multi": 256, "sar": 64}[task],
        epochs=6 if task in ("pan", "sar") else 12,
        lr=0.001
        if kind == "moco_probe" or task in ("multi", "lidar")
        else 0.0001
        if parent
        else 0.00005,
        parent=record["weights"][f"{seed}/pan/{kind}/best.safetensors"] if parent else None,
    )
    torch.manual_seed(seed)
    labels = info[task]["labels"]
    net = build(bank, task, kind, seed, len(labels)).to(device)
    data, _, norm = inputs(bank / task, info[task], task, device, deadline)
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    if meta.exists():
        report = load(meta)
        if report["config"] != cfg or digest(best) != report["sha256"]:
            raise ValueError("Incompatible saved fit")
        net.load_state_dict(load_file(str(best)))
    else:
        report = fit(net, data, folder, cfg, device, deadline)
        if parent and mean(report["initial"].values()) >= report["score"]:
            net.load_state_dict(build(bank, task, kind, seed, len(labels)).state_dict())
            report.update(epoch=0, score=mean(report["initial"].values()))
        snapshot(net, best)
        report.update(config=cfg, normalization=norm, labels=labels, sha256=digest(best))
        write(meta, report)
        (folder / "resume.pt").unlink(missing_ok=True)
    path = folder / "pred.safetensors"
    ms = timing(net, data["validation"][0])
    saved = {k: predict(net, data[k][0], deadline, cfg["batch"]).cpu() for k in ("validation", "test")}
    atomic(saved, path)
    test = metrics(task, saved["test"], data["test"][1].cpu(), None)
    if task == "lidar":
        y = data["test"][1].cpu()
        test["ground_recall"] = float((saved["test"].argmax(1)[y == 1] == 1).float().mean())
    write(
        folder / "result.json",
        dict(
            test=test,
            ms=ms,
            epoch=report["epoch"],
            validation=report["score"],
            sha256=report["sha256"],
            predictions=digest(path),
        ),
    )


def execute(bank, out, record, lane, device, deadline):
    info = load(bank / "ready.json")["tasks"]
    queue = jobs()[lane]
    progress = out / f"lane{lane}.json"
    try:
        for i, (task, kind, seed) in enumerate(queue):
            folder = out / str(seed) / task / kind
            check(deadline)
            if not (folder / "result.json").exists():
                write(
                    progress, dict(complete=False, done=i, total=len(queue), current=[task, kind, seed])
                )
                print("Lane", lane, i + 1, len(queue), task, kind, seed, flush=True)
                trial(bank, out, record, info, task, kind, seed, device, deadline)
                gc.collect()
                torch.cuda.empty_cache()
            verified(folder)
        write(progress, dict(complete=True, done=len(queue), total=len(queue)))
    except Pause:
        print("Paused lane", lane, flush=True)


def summarize(bank, out, record):
    weights = {}
    summary = {}
    info = load(bank / "ready.json")["tasks"]
    for task, keys in KINDS.items():
        if task not in info:
            continue
        runs = {}
        truth = targets(bank, task)
        features = {k: describe(read(bank / task, k, sha)[0]) for k, sha in info[task]["files"].items()}
        for seed in SEEDS:
            rows = {}
            saved = {}
            for kind in keys:
                folder = out / str(seed) / task / kind
                row = verified(folder)
                rows[kind] = row
                weights[(folder / "best.safetensors").relative_to(out).as_posix()] = row["sha256"]
                for i in range(len(load(folder / "fit.json")["history"])):
                    p = folder / f"epoch-{i + 1:02d}.safetensors"
                    sha = load(p.with_suffix(".json"))["sha"]
                    if digest(p) != sha:
                        raise ValueError("Changed epoch weights")
                    weights[p.relative_to(out).as_posix()] = sha
                saved[kind] = load_file(str(folder / "pred.safetensors"))
            row, pred = route(
                saved,
                *truth[:2],
                features,
                info[task]["domains"]["test"],
                {k: r["ms"] for k, r in rows.items()},
            )
            path = out / str(seed) / task / "router_v4.safetensors"
            atomic(pred, path)
            rows["router_v4"] = dict(**row, predictions=digest(path))
            runs[str(seed)] = rows
        metric = "macro_f1"
        stats = {}
        for kind in rows:
            values = [r[kind]["test"][metric] for r in runs.values()]
            stats[kind] = dict(mean=mean(values), sd=stdev(values))
        stats["router_v4"]["coverage"] = mean(r["router_v4"]["coverage"] for r in runs.values())
        summary[task] = dict(metric=metric, stats=stats, runs=runs)
        print(task, stats, flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", summary)
