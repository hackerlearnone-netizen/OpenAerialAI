"""Independent two-device jobs. Held-out sensor evaluation after model selection."""

import gc
from statistics import mean, stdev

import torch
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from safetensors.torch import load_file
from sensors import inputs
from sensors02.training import atomic, predict
from sensors34 import SEEDS, verified
from sensors34.report import targets
from sensors913 import snapshot
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest, read

from .data import prepare as prepare
from .models import KINDS, build
from .registry import publish
from .router import flatten, folds, metric, quality, route


def jobs():
    lanes = [[], []]
    for i, (task, keys) in enumerate(KINDS.items()):
        for j, seed in enumerate(SEEDS):
            for k, kind in enumerate(keys):
                lanes[(i + j + k) % 2].append((task, kind, seed))
    return lanes


def trial(bank, out, record, info, task, kind, seed, device, deadline):
    folder = out / str(seed) / task / kind
    folder.mkdir(exist_ok=True, parents=True)
    labels = info[task]["labels"]
    cfg = dict(
        task=task,
        kind=kind,
        seed=seed,
        batch=dict(multi=256, pan=32, lidar=256, sar=8, hyper=256)[task],
        epochs=10,
        lr=0.001,
    )
    torch.manual_seed(seed)
    net = build(task, kind, len(labels)).to(device)
    data, _, norm = inputs(bank / task, info[task], task, device, deadline)
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    if not meta.exists():
        x, y = data["train"]
        counts = torch.tensor(info[task]["support"]["train"], device=device, dtype=torch.float)
        weights = (counts.max() / counts).sqrt().clamp_max(20)
        vx, vy = data["validation"]
        ids = folds(len(vx))[0].to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], foreach=False)
        resume = folder / "resume.pt"
        epoch = (
            torch.load(resume, map_location="cpu", weights_only=True)["epoch"] if resume.exists() else 0
        )

        def step(idx):
            net.train()
            a, b = x[idx], y[idx].long()
            if task in ("pan", "sar") and torch.rand(()) < 0.5:
                a = a.flip(-1)
                if task == "sar":
                    b = b.flip(-1)
            z = net(a)
            loss = F.cross_entropy(z, b, weight=weights, ignore_index=255)
            if task == "sar":
                p = z.softmax(1)[:, 1] * (b != 255)
                loss = loss + 1 - (2 * (p * (b == 1)).sum() + 1) / (p.sum() + (b == 1).sum() + 1)
            return loss

        def validate():
            nonlocal epoch
            z = predict(net, vx[ids], deadline, cfg["batch"])
            score = metric(task, *flatten(z, vy[ids]))
            epoch += 1
            p = folder / f"epoch-{epoch:02d}.safetensors"
            snapshot(net, p)
            write(p.with_suffix(".json"), dict(sha=digest(p), score=score))
            print(task, kind, seed, epoch, score, flush=True)
            return score

        report = train(
            net,
            opt,
            folder,
            deadline,
            config=cfg,
            count=len(x),
            device=device,
            loss_fn=step,
            validate=validate,
            maximize=True,
        )
        snapshot(net, best)
        report.update(config=cfg, normalization=norm, labels=labels, sha256=digest(best))
        write(meta, report)
        resume.unlink(missing_ok=True)
    else:
        report = load(meta)
        if report["config"] != cfg or digest(best) != report["sha256"]:
            raise ValueError("Changed fit")
        net.load_state_dict(load_file(str(best)))
    path = folder / "pred.safetensors"
    saved = {k: predict(net, data[k][0], deadline, cfg["batch"]).cpu() for k in ("validation", "test")}
    if not all(torch.isfinite(z).all() for z in saved.values()):
        raise ValueError("Nonfinite logits")
    atomic(saved, path)
    test = quality(task, *flatten(saved["test"], data["test"][1].cpu()))
    write(
        folder / "result.json",
        dict(
            test=test,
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
            check(deadline)
            folder = out / str(seed) / task / kind
            write(progress, dict(complete=False, done=i, total=len(queue), current=[task, kind, seed]))
            if not (folder / "result.json").exists():
                print("Lane", lane, i + 1, len(queue), task, kind, seed, flush=True)
                trial(bank, out, record, info, task, kind, seed, device, deadline)
                gc.collect()
                torch.cuda.empty_cache()
            verified(folder)
        write(progress, dict(complete=True, done=len(queue), total=len(queue)))
    except Pause:
        print("Paused lane", lane, flush=True)


def summarize(bank, out, record):
    info = load(bank / "ready.json")["tasks"]
    weights = {}
    summary = {}
    for task, keys in KINDS.items():
        yv, yt, _ = targets(bank, task)
        features = {}
        for part, sha in info[task]["files"].items():
            x = read(bank / task, part, sha)[0].float()
            x = x.flatten(1) if task == "hyper" else x.flatten(2)
            features[part] = x if task == "hyper" else torch.cat([x.mean(2), x.std(2)], 1)
            del x
        runs = {}
        for seed in SEEDS:
            saved = {}
            rows = {}
            for kind in keys:
                folder = out / str(seed) / task / kind
                row = verified(folder)
                rows[kind] = row
                weights[(folder / "best.safetensors").relative_to(out).as_posix()] = row["sha256"]
                for i in range(load(folder / "fit.json")["config"]["epochs"]):
                    p = folder / f"epoch-{i + 1:02d}.safetensors"
                    sha = load(p.with_suffix(".json"))["sha"]
                    if digest(p) != sha:
                        raise ValueError("Changed epoch weights")
                    weights[p.relative_to(out).as_posix()] = sha
                saved[kind] = load_file(str(folder / "pred.safetensors"))
            row, pred = route(task, saved, yv, yt, info[task]["domains"], features)
            path = out / str(seed) / task / "router_v5.safetensors"
            atomic(pred, path)
            rows["router_v5"] = dict(**row, predictions=digest(path))
            runs[str(seed)] = rows
            del saved, pred
        stats = {}
        key = "water_iou" if task == "sar" else "macro_f1"
        for kind in rows:
            values = [r[kind]["test"][key] for r in runs.values()]
            stats[kind] = dict(mean=mean(values), sd=stdev(values))
        stats["router_v5"]["coverage"] = mean(r["router_v5"]["coverage"] for r in runs.values())
        summary[task] = dict(
            metric=key, stats=stats, runs=runs, diagnostics=info[task].get("diagnostics")
        )
        print(task, stats, flush=True)
    write(out / "weights.json", weights)
    publish(bank, out, summary)
    write(out / "summary.json", summary)
