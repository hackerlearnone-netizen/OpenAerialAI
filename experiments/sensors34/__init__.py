"""A serial queue per device. Jobs are uniquely addressed by family, model and seed."""

import gc

import torch
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from safetensors.torch import load_file
from sensors import inputs, metrics
from sensors02.training import atomic, objective, predict

from openaerialai.tracks.common import restore, trainable
from openaerialai.tracks.prepare import digest

from . import detection
from .models import TASKS, continued, detector, small

SEEDS = (42, 137, 2026)
EXTEND = {
    "sar": ("residual", "moco"),
    "thermal": ("cnn", "residual", "dilated"),
    "temporal": ("gru", "transformer"),
}


def jobs(version):
    if version == "03":
        return [
            [
                (t, k, 42)
                for i, (t, ks) in enumerate(TASKS.items())
                for j, k in enumerate(ks)
                if (i + j) % 2 == lane
            ]
            for lane in (0, 1)
        ]
    # Start one expensive branch per GPU, then alternate the remaining fits.
    lanes = [[], []]
    for i, seed in enumerate(SEEDS):
        for task, ks in EXTEND.items():
            for j, k in enumerate(ks):
                lanes[(i + j) % 2].append((task, k, seed))
        lanes[i % 2].insert(len(lanes[i % 2]) - 3, ("detection", "frcnn", seed))
    return lanes


def config(version, task, kind, seed):
    det = task == "detection"
    moco = kind == "moco"
    return dict(
        task=task,
        kind=kind,
        seed=seed,
        batch=2 if det else 32 if moco else 64 if task in ("thermal", "pan") else 256,
        epochs=5 if det else 20 if version == "03" else 12 if moco else 15,
        lr=0.0001 if det else 0.00002 if moco else 0.001 if version == "03" else 0.00015,
    )


def fit(net, data, labels, norm, novel, cfg, folder, device, deadline):
    task = cfg["task"]
    det = task == "detection"
    x, y = data["train"]
    batch = cfg["batch"]
    model = net.to(device)
    best = folder / "best.safetensors"
    meta = folder / "fit.json"
    if meta.exists():
        report = load(meta)
        if report["config"] != cfg or digest(best) != report["sha256"]:
            raise ValueError("Invalid saved fit")
        model.load_state_dict(load_file(str(best)))
    else:
        pos = None
        if task == "thermal":
            pos = ((len(y) - y.sum(0)) / y.sum(0).clamp_min(1)).sqrt().clamp(1, 4)

        def step(ids):
            if det:
                return detection.loss(model, x, y, ids, device)
            model.train()
            if cfg["kind"] == "moco":
                model[0].eval()
            a = x[ids]
            if task in ("pan", "thermal") and torch.rand(()) < 0.5:
                a = a.flip(-1)
            logits = model(a)
            if pos is not None:
                return torch.nn.functional.binary_cross_entropy_with_logits(
                    logits + pos.log(), y[ids], pos_weight=pos
                )
            return objective(task, logits, y[ids])

        def val():
            if det:
                score = detection.evaluate(model, data["validation"], deadline, device)["AP50"]
            else:
                vx, vy = data["validation"]
                score = float(objective(task, predict(model, vx, deadline, batch), vy))
            print(task, cfg["kind"], cfg["seed"], "validation", round(score, 5), flush=True)
            return score

        parent = trainable(model) if "parent" in cfg else None
        initial = val() if parent is not None else None
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], foreach=False
        )
        report = train(
            model,
            opt,
            folder,
            deadline,
            config=cfg,
            count=len(y),
            device=device,
            loss_fn=step,
            validate=val,
            maximize=det,
        )
        del opt
        if initial is not None:
            report["initial"] = initial
            if initial <= report["score"]:
                restore(model, parent)
                report.update(epoch=0, score=initial)
        atomic(model.state_dict(), best)
        report.update(config=cfg, labels=labels, normalization=norm, sha256=digest(best))
        write(meta, report)
        (folder / "resume.pt").unlink(missing_ok=True)
    if det:
        test = detection.evaluate(model, data["test"], deadline, device, folder)
    else:
        saved = {k: predict(model, data[k][0], deadline, batch).cpu() for k in ("validation", "test")}
        test = metrics(task, saved["test"], data["test"][1].cpu(), novel)
        atomic(saved, folder / "pred.safetensors")
    write(
        folder / "result.json",
        dict(
            test=test,
            epoch=report["epoch"],
            validation=report["score"],
            sha256=report["sha256"],
            predictions=digest(folder / ("detections.json" if det else "pred.safetensors")),
        ),
    )


def verified(folder):
    row = load(folder / "result.json")
    f = "detections.json" if folder.name == "frcnn" else "pred.safetensors"
    if digest(folder / "best.safetensors") != row["sha256"] or digest(folder / f) != row["predictions"]:
        raise ValueError("Corrupt completed result " + str(folder))
    return row


def execute(version, bank, old, prior, out, record, lane, device, deadline):
    tasks = load(bank / "ready.json")["tasks"]
    inputs_root = bank if version == "03" else prior
    if version == "04":
        info = load(prior / "ready.json")["tasks"]
    else:
        info = tasks
    queue = jobs(version)[lane]
    progress = out / f"lane{lane}.json"
    try:
        for i, (task, kind, seed) in enumerate(queue):
            folder = out / str(seed) / task / kind
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "result.json").exists():
                verified(folder)
                continue
            write(progress, dict(done=i, total=len(queue), current=[task, kind, seed], complete=False))
            check(deadline)
            print("Lane", lane, i + 1, len(queue), task, kind, seed, flush=True)
            torch.manual_seed(seed)
            cfg = config(version, task, kind, seed)
            if task == "detection":
                data = detection.data(bank, tasks)
                net = detector(bank)
                labels, norm, novel = detection.LABELS, None, None
            else:
                data, novel, norm = inputs(inputs_root / task, info[task], task, device, deadline)
                labels = info[task]["labels"]
                if version == "03":
                    net = small(task, kind, len(labels))
                else:
                    net = continued(task, kind, bank, old, record)
                    cfg["parent"] = record["tasks"][task]["experts"][kind]["sha256"]
            check(deadline)
            fit(net, data, labels, norm, novel, cfg, folder, device, deadline)
            verified(folder)
            del net, data
            gc.collect()
            torch.cuda.empty_cache()
        write(progress, dict(complete=True, done=len(queue), total=len(queue)))
    except Pause:
        print("Paused lane", lane, flush=True)
