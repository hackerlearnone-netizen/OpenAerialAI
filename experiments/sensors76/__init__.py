"""Sensors76-78. Continue private Sensors04 checkpoints on controlled corruptions."""

import gc
import shutil
from statistics import mean

import torch
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from safetensors.torch import load_file
from sensors import inputs, metrics, model
from sensors02.training import atomic, objective, predict
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

SEEDS = (42, 137, 2026)
EXPERTS = {
    "sar": ("residual", "moco"),
    "thermal": ("dilated", "residual"),
    "temporal": ("gru", "transformer"),
}


def jobs(lane):
    return [
        (task, kinds[(lane + i + j) % 2], seed)
        for i, seed in enumerate(SEEDS)
        for j, (task, kinds) in enumerate(EXPERTS.items())
    ]


def network(task, kind, n):
    if kind != "moco":
        return model(task, kind, n)
    from sensors34.models import Normalize
    from torchvision.models import resnet50

    net = resnet50(weights=None)
    net.conv1 = torch.nn.Conv2d(2, 64, 7, 2, 3, bias=False)
    net.fc = torch.nn.Identity()
    return torch.nn.Sequential(net, Normalize(), torch.nn.Linear(2048, n))


def parent(task, kind, seed):
    return f"{seed}/{task}/{kind}/best.safetensors"


def prepare(bank, prior, record, source, deadline):
    data, trained = prior
    tasks = record["prior"]["tasks"]
    if load(data / "ready.json") != record["prior"]:
        raise ValueError("Expected original Sensors01 data or Sensors04 prior")
    assets = {}

    def copy(src, name, sha):
        check(deadline)
        dest = bank / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or digest(dest) != sha:
            tmp = dest.with_suffix(".part")
            shutil.copyfile(src, tmp)
            if digest(tmp) != sha:
                raise ValueError(f"Invalid private artifact: {name}")
            tmp.replace(dest)
        assets[name] = sha

    for task, kinds in EXPERTS.items():
        for split, sha in tasks[task]["files"].items():
            name = f"{task}/{split}.safetensors"
            copy(data / name, name, sha)
        for kind in kinds:
            for seed in SEEDS:
                name = parent(task, kind, seed)
                copy(trained / name, name, record["weights"][name])
                net = network(task, kind, len(tasks[task]["labels"]))
                net.load_state_dict(load_file(str(bank / name)))
                del net
        print("Verified", task, flush=True)
    write(bank / "ready.json", {"assets": assets, "source": source, "tasks": tasks})
    print("CPU ready. Save sensors76-data privately.", flush=True)


def degrade(task, x, random=False):
    if task == "temporal":
        z = x.clone()
        start = (
            int(torch.randint(0, x.size(-1) - 5, ()).item())
            if random
            else (x.size(-1) - 6) // 2
        )
        z[..., start : start + 6] = 0
        return z
    low = F.avg_pool2d(x, 2)
    return F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)


def trial(bank, folder, task, kind, seed, info, device, end):
    torch.manual_seed(seed)
    folder.mkdir(parents=True, exist_ok=True)
    data, novel, norm = inputs(bank / task, info, task, device, end)
    labels = info["labels"]
    net = network(task, kind, len(labels))
    path = bank / parent(task, kind, seed)
    net.load_state_dict(load_file(str(path)))
    net.to(device)
    batch = 32 if kind == "moco" or task == "thermal" else 128
    cfg = {
        "seed": seed,
        "batch": batch,
        "epochs": 8,
        "kind": kind,
        "task": task,
        "parent": digest(path),
        "lr": 1e-5 if kind == "moco" else 1e-4,
    }
    x, y = data["train"]

    def step(ids):
        net.train()
        if kind == "moco":
            net[0].eval()
        a = x[ids]
        if task == "thermal" and torch.rand(()) < 0.5:
            a = a.flip(-1)
        mixed = torch.rand(len(a), device=device) < 0.35
        if mixed.any():
            a = a.clone()
            a[mixed] = degrade(task, a[mixed], True)
        return objective(task, net(a), y[ids])

    def predictions(split):
        a, b = data[split]
        result = {}
        for tag in ("clean", "stress"):
            rows = []
            for block in a.split(batch):
                check(end)
                z = block if tag == "clean" else degrade(task, block)
                rows.append(predict(net, z, end, batch).cpu())
            result[tag] = torch.cat(rows)
        return result, b.cpu()

    def loss_pair():
        scores, b = predictions("validation")
        return {k: float(objective(task, z, b)) for k, z in scores.items()}

    initial = loss_pair()
    resume = folder / "resume.pt"
    epoch = 0
    if resume.exists():
        epoch = torch.load(resume, map_location="cpu", weights_only=True)["epoch"]

    def validate():
        nonlocal epoch
        row = loss_pair()
        epoch += 1
        atomic(net.state_dict(), folder / f"epoch-{epoch:02}.safetensors")
        print(task, kind, seed, epoch, row, flush=True)
        # A candidate must preserve both parent losses before improving their mean.
        if any(row[k] > initial[k] for k in row):
            return 1 + mean(initial.values()) + mean(row.values())
        return mean(row.values())

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], foreach=False)
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    if not meta.exists():
        fit = train(
            net,
            opt,
            folder,
            end,
            config=cfg,
            count=len(y),
            device=device,
            loss_fn=step,
            validate=validate,
        )
        atomic(net.state_dict(), folder / "candidate.safetensors")
        if fit["score"] >= mean(initial.values()):
            net.load_state_dict(load_file(str(path)))
            fit.update(epoch=0, score=mean(initial.values()))
        atomic(net.state_dict(), best)
        write(
            meta,
            dict(
                fit,
                config=cfg,
                initial=initial,
                labels=labels,
                normalization=norm,
                sha256=digest(best),
                candidate=digest(folder / "candidate.safetensors"),
            ),
        )
    fit = load(meta)
    if (
        fit["config"] != cfg
        or digest(best) != fit["sha256"]
        or digest(folder / "candidate.safetensors") != fit["candidate"]
    ):
        raise ValueError("Inconsistent continuation fit")
    results = {}
    for mode, file in (("selected", best), ("parent", path)):
        net.load_state_dict(load_file(str(file)))
        pred, target = predictions("test")
        results[mode] = {k: metrics(task, z, target, novel) for k, z in pred.items()}
        atomic(pred, folder / f"{mode}.safetensors")
    write(
        folder / "result.json",
        dict(
            results,
            epoch=fit["epoch"],
            sha256=fit["sha256"],
            candidate=fit["candidate"],
            parent_sha256=cfg["parent"],
        ),
    )


def verified(folder):
    row = load(folder / "result.json")
    for file, key in [("best", "sha256"), ("candidate", "candidate")]:
        if digest(folder / f"{file}.safetensors") != row[key]:
            raise ValueError("Changed checkpoint")
    return row


def execute(bank, out, record, lane, device, deadline):
    queue = jobs(lane)
    progress = out / f"lane{lane}.json"
    try:
        for index, (task, kind, seed) in enumerate(queue):
            folder = out / str(seed) / task / kind
            if (folder / "result.json").exists():
                verified(folder)
                continue
            write(progress, {"complete": False, "done": index})
            check(deadline)
            print("T4", lane, index + 1, len(queue), task, kind, seed, flush=True)
            trial(
                bank,
                folder,
                task,
                kind,
                seed,
                record["prior"]["tasks"][task],
                device,
                deadline,
            )
            gc.collect()
            torch.cuda.empty_cache()
        write(progress, {"complete": True, "done": len(queue)})
    except Pause:
        print("Paused lane", lane, flush=True)


def summarize(bank, out, record):
    groups = {}
    weights = {}
    for task, kinds in EXPERTS.items():
        metric = "macro_ap" if task == "thermal" else "accuracy"
        for kind in kinds:
            runs = {}
            for seed in SEEDS:
                key = parent(task, kind, seed)
                row = verified((out / key).parent)
                if row["parent_sha256"] != record["weights"][key]:
                    raise ValueError("Changed parent")
                runs[str(seed)] = row
                weights[key] = row["sha256"]
                weights[key.replace("best.", "candidate.")] = row["candidate"]
                for epoch in range(1, 9):
                    rel = key.replace("best.", f"epoch-{epoch:02}.")
                    weights[rel] = digest(out / rel)
            groups[task + "/" + kind] = {
                "metric": metric,
                "runs": runs,
                "means": {
                    mode: {
                        split: mean(r[mode][split][metric] for r in runs.values())
                        for split in ("clean", "stress")
                    }
                    for mode in ("parent", "selected")
                },
            }
    write(
        out / "summary.json",
        {
            "groups": groups,
            "weights": weights,
            "release_eligible": False,
            "data": digest(bank / "ready.json"),
        },
    )
