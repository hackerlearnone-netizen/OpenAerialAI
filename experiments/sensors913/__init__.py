"""Two independent T4 queues with per-epoch snapshots and recoverable active fits."""

import gc
from statistics import mean, stdev

import torch
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from safetensors.torch import load_file
from sensors import inputs, metrics
from sensors02.training import atomic, predict
from sensors34 import SEEDS, detection, verified
from sensors34.report import targets

from openaerialai.tracks.prepare import digest, read

from .data import prepare as prepare
from .models import build
from .router import f1, route, timing

KINDS = {
    "detection": ("frcnn",),
    "lidar": ("point", "multiscale", "attention"),
    "pan": ("raw", "contrast", "dilated"),
    "sar": ("imagenet", "mobile", "efficient"),
    "crop": ("tcn", "tiny", "small"),
    "multi": ("tcn", "tiny", "small"),
}


def snapshot(net, path):
    # T5 ties embedding weights. Export independent CPU storage for safetensors.
    atomic({k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}, path)


def jobs(thermal=True):
    lanes = [[], []]
    for task, keys in KINDS.items():
        if task == "detection" and not thermal:
            continue
        for i, seed in enumerate(SEEDS):
            for j, kind in enumerate(keys):
                lane = (i + j) % 2
                if task in ("pan", "multi"):
                    lane = 1 - lane
                lanes[lane].append((task, kind, seed))
    return lanes


def external(net, bank, info, folder, device, deadline):
    if digest(bank / "flir.json") != info["boxes"]:
        raise ValueError("Changed FLIR annotations")
    x, _ = read(bank, "flir", info["images"])
    rows = load(bank / "flir.json")
    predictions = []
    for i in range(0, len(rows), 128):
        check(deadline)
        path = folder / f"flir-{i}.json"
        if not path.exists():
            tmp = folder / "external"
            tmp.mkdir(exist_ok=True)
            detection.evaluate(net, (x[i : i + 128], rows[i : i + 128]), deadline, device, tmp)
            write(path, load(tmp / "detections.json")["rows"])
        predictions.extend([[idx + i, *r] for idx, *r in load(path)])
    return detection.ap50(rows, predictions)


def setup(bank, task, kind, seed, info, device, deadline):
    det = task == "detection"
    labels = detection.LABELS if det else info[task]["labels"]
    net = build(bank, task, kind, seed, len(labels)).to(device)
    if not det:
        data, _, norm = inputs(bank / task, info[task], task, device, deadline)
        return net, data, labels, norm
    meta = info[task]
    data = detection.data(bank, meta)
    for split in ("train", "validation"):
        key = "flir_" + split
        if digest(bank / (key + ".json")) != meta[key]["boxes"]:
            raise ValueError("Modified FLIR labels")
        x, _ = read(bank, key, meta[key]["images"])
        rows = load(bank / (key + ".json"))
        if split == "train":
            a, b = data["train"]
            data["train"] = torch.cat([a, x]), b + rows
        else:
            data[key] = x, rows
    return net, data, labels, None


def fit(net, data, folder, cfg, device, deadline):
    task, kind = cfg["task"], cfg["kind"]
    det = task == "detection"
    x, y = data["train"]
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=cfg["lr"], foreach=False
    )
    resume = folder / "resume.pt"
    epoch = torch.load(resume, map_location="cpu", weights_only=True)["epoch"] if resume.exists() else 0
    weights = None
    if task == "lidar":
        counts = y.bincount().float()
        weights = (counts.max() / counts).sqrt()

    def step(ids):
        if det:
            return detection.loss(net, x, y, ids, device)
        net.train(task != "sar")
        a = x[ids]
        if task in ("pan", "sar") and torch.rand(()) < 0.5:
            a = a.flip(-1)
        return torch.nn.functional.cross_entropy(net(a), y[ids], weight=weights)

    def score():
        if det:
            return {
                k: detection.evaluate(net, data[split], deadline, device)["AP50"]
                for k, split in [("hit", "validation"), ("flir", "flir_validation")]
            }
        vx, vy = data["validation"]
        logits = predict(net, vx, deadline, cfg["batch"])
        return dict(f1=f1(logits, vy))

    def validate():
        nonlocal epoch
        scores = score()
        value = mean(scores.values())
        epoch += 1
        path = folder / f"epoch-{epoch:02d}.safetensors"
        snapshot(net, path)
        write(path.with_suffix(".json"), dict(scores=scores, sha=digest(path)))
        print(task, kind, cfg["seed"], epoch, scores, flush=True)
        return value

    if cfg["parent"] and not (folder / "initial.json").exists():
        write(folder / "initial.json", score())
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
    if cfg["parent"]:
        report["initial"] = load(folder / "initial.json")
    return report


def trial(bank, out, record, info, task, kind, seed, device, deadline):
    folder = out / str(seed) / task / kind
    folder.mkdir(parents=True, exist_ok=True)
    det = task == "detection"
    tuned = kind in ("tiny", "small")
    parent = det or kind == "imagenet" or (task == "crop" and tuned)
    cfg = dict(
        task=task,
        kind=kind,
        seed=seed,
        batch=2
        if det
        else 16
        if task == "multi" and tuned
        else 32
        if task == "pan"
        else 64
        if task == "sar" or tuned
        else 128,
        epochs=3 if det else 6 if task == "sar" or tuned else 12,
        lr=2e-5 if det else 5e-5 if tuned or task == "sar" else 0.001,
        parent=record["runs"]["weights"][f"{seed}/{task}/{kind}/best.safetensors"] if parent else None,
    )
    torch.manual_seed(seed)
    net, data, labels, norm = setup(bank, task, kind, seed, info, device, deadline)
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
    if det:
        path = folder / "detections.json"
        if not (folder / "hit.json").exists():
            test = detection.evaluate(net, data["test"], deadline, device, folder)
            write(folder / "hit.json", dict(test=test, sha=digest(path)))
        hit = load(folder / "hit.json")
        if digest(path) != hit["sha"]:
            raise ValueError("Damaged detections")
        test = hit["test"]
        del data
        test["flir"] = external(net, bank, info["detection"]["flir"], folder, device, deadline)
        ms = None
    else:
        path = folder / "pred.safetensors"
        ms = timing(net, data["validation"][0])
        saved = {
            k: predict(net, data[k][0], deadline, cfg["batch"]).cpu() for k in ("validation", "test")
        }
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


def detector_policy(folder, row, baseline):
    initial = load(folder / "initial.json")
    scores = load(folder / f"epoch-{row['epoch']:02d}.json")["scores"] if row["epoch"] else initial
    chosen = {k: "mixed" if scores[k] > initial[k] else "parent" for k in scores}

    def pick(k):
        source = row["test"] if chosen[k] == "mixed" else baseline
        return source if k == "hit" else source["flir"]

    return dict(
        sources=chosen,
        validation=dict(parent=initial, mixed=scores),
        test=dict(AP50=pick("hit")["AP50"], flir=pick("flir")),
    )


def execute(bank, out, record, lane, device, deadline):
    info = load(bank / "ready.json")["tasks"]
    queue = jobs("detection" in info)[lane]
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
        det = task == "detection"
        if not det:
            truth = targets(bank, task)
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
                if not det:
                    saved[kind] = load_file(str(folder / "pred.safetensors"))
            if saved:
                domains = info[task].get(
                    "domains", {k: [task] * len(y) for k, y in zip(("validation", "test"), truth[:2])}
                )
                rows["router_v3"] = route(
                    task, saved, *truth[:2], domains, {k: r["ms"] for k, r in rows.items()}
                )
            else:
                baseline = record["runs"]["tasks"][task]["runs"][str(seed)]["frcnn"]["test"]
                rows["router_v3"] = detector_policy(folder, row, baseline)
            runs[str(seed)] = rows
        metric = "AP50" if det else "macro_f1"
        stats = {}
        for kind in rows:
            values = [r[kind]["test"][metric] for r in runs.values()]
            stats[kind] = dict(mean=mean(values), sd=stdev(values))
        if det:
            values = [r["frcnn"]["test"]["flir"]["AP50"] for r in runs.values()]
            stats["flir"] = dict(mean=mean(values), sd=stdev(values))
            stats["router_flir"] = dict(
                mean=mean(r["router_v3"]["test"]["flir"]["AP50"] for r in runs.values())
            )
            stats["frcnn"]["change_vs_06"] = (
                stats["frcnn"]["mean"] - record["runs"]["tasks"][task]["stats"]["frcnn"]["mean"]
            )
        summary[task] = dict(metric=metric, stats=stats, runs=runs)
        print(task, stats, flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", summary)
