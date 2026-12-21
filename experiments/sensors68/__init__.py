"""Two independent T4 queues with per-epoch snapshots and recoverable active fits."""

import gc
from statistics import mean, stdev
import torch
from hl.checkpoint import check, train, Pause
from hl.data import load, write
from safetensors.torch import load_file
from sensors import inputs, metrics
from sensors02.training import atomic, predict
from sensors34 import SEEDS, detection, detector, verified
from sensors34.report import evaluate, targets
from openaerialai.tracks.prepare import digest, read
from .models import classifier, embed
from .data import prepare as prepare

KINDS = {
    "detection": ("frcnn",),
    "sar": ("residual", "moco", "imagenet"),
    "crop": ("transformer", "tiny", "small"),
    "breizh": ("transformer", "tiny", "small"),
}


def jobs():
    lanes = [[], []]
    for task, keys in KINDS.items():
        for i, seed in enumerate(SEEDS):
            for j, kind in enumerate(keys):
                lane = (i + j) % 2
                if kind == "moco":
                    lane = 1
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


def setup(bank, task, kind, seed, record, info, device, deadline):
    if task == "detection":
        net = detector(bank)
        path = bank / f"parent-{seed}.safetensors"
        if digest(path) != record["weights"][f"{seed}/detection/frcnn/best.safetensors"]:
            raise ValueError("Modified detector checkpoint")
        net.load_state_dict(load_file(str(path)))
        net.transform.min_size = (512,)
        net.transform.max_size = 640
        data = detection.data(bank, record["cpu"]["tasks"])
        x, rows = data["train"]
        extra = [i for i, (_, boxes) in enumerate(rows) if any(b[0] == 4 for b in boxes)]
        data["train"] = (torch.cat([x, x[extra]]), rows + [rows[i] for i in extra])
        return net.to(device), data, detection.LABELS, None
    data, _, norm = inputs(bank / task, info[task], task, device, deadline)
    labels = info[task]["labels"]
    if kind in ("tiny", "small"):
        data = embed(bank, kind, data, device, deadline)
    net = classifier(bank, task, kind, len(labels))
    return net.to(device), data, labels, norm


def fit(net, data, folder, cfg, device, deadline):
    task, kind = cfg["task"], cfg["kind"]
    det = task == "detection"
    x, y = data["train"]
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=cfg["lr"], foreach=False
    )
    resume = folder / "resume.pt"
    epoch = torch.load(resume, map_location="cpu", weights_only=True)["epoch"] if resume.exists() else 0

    def step(ids):
        if det:
            return detection.loss(net, x, y, ids, device)
        net.train(kind not in ("moco", "imagenet"))
        a = x[ids]
        if task == "sar" and torch.rand(()) < 0.5:
            a = a.flip(-1)
        return torch.nn.functional.cross_entropy(net(a), y[ids])

    def score():
        if det:
            return detection.evaluate(net, data["validation"], deadline, device)["AP50"]
        vx, vy = data["validation"]
        z = predict(net, vx, deadline, cfg["batch"])
        return float((z.argmax(1) == vy).float().mean())

    def validate():
        nonlocal epoch
        value = score()
        epoch += 1
        path = folder / f"epoch-{epoch:02d}.safetensors"
        atomic(net.state_dict(), path)
        write(path.with_suffix(".json"), dict(validation=value, sha=digest(path)))
        print(task, kind, cfg["seed"], epoch, "validation", value, flush=True)
        return value

    if det and not (folder / "initial.json").exists():
        write(folder / "initial.json", dict(score=score()))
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
    if det:
        report["initial"] = load(folder / "initial.json")["score"]
    return report


def trial(bank, out, record, info, task, kind, seed, device, deadline):
    folder = out / str(seed) / task / kind
    folder.mkdir(parents=True, exist_ok=True)
    det = task == "detection"
    cfg = dict(
        task=task,
        kind=kind,
        seed=seed,
        batch=2 if det else 64 if task == "sar" else 128,
        epochs=5 if det else 10 if task == "sar" else 16,
        lr=3e-5 if det or kind in ("moco", "imagenet") else 0.001,
    )
    if det:
        cfg["parent"] = record["weights"][f"{seed}/detection/frcnn/best.safetensors"]
    torch.manual_seed(seed)
    net, data, labels, norm = setup(bank, task, kind, seed, record, info, device, deadline)
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    if meta.exists():
        report = load(meta)
        if report["config"] != cfg or digest(best) != report["sha256"]:
            raise ValueError("Incompatible saved fit")
        net.load_state_dict(load_file(str(best)))
    else:
        report = fit(net, data, folder, cfg, device, deadline)
        if det and report["initial"] >= report["score"]:
            net.load_state_dict(load_file(str(bank / f"parent-{seed}.safetensors")))
            report.update(score=report["initial"], epoch=0)
        atomic(net.state_dict(), best)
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
        test["flir"] = external(net, bank, info["flir"], folder, device, deadline)
    else:
        path = folder / "pred.safetensors"
        saved = {
            k: predict(net, data[k][0], deadline, cfg["batch"]).cpu() for k in ("validation", "test")
        }
        atomic(saved, path)
        test = metrics(task, saved["test"], data["test"][1].cpu(), None)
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
    for task, keys in KINDS.items():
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
                rows["router"] = evaluate(task, saved, *truth)
            runs[str(seed)] = rows
        metric = "AP50" if det else "accuracy"
        stats = {}
        for kind in rows:
            values = [r[kind]["test"][metric] for r in runs.values()]
            stats[kind] = dict(mean=mean(values), sd=stdev(values))
        if det:
            values = [r["frcnn"]["test"]["flir"]["AP50"] for r in runs.values()]
            stats["flir"] = dict(mean=mean(values), sd=stdev(values))
            stats["frcnn"]["change_vs_04"] = (
                stats["frcnn"]["mean"] - record["tasks"][task]["stats"]["frcnn"]["mean"]
            )
        summary[task] = dict(metric=metric, stats=stats, runs=runs)
        print(task, stats, flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", summary)
