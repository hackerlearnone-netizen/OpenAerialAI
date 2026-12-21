"""Class-balanced warm starts and a separate PAN transfer control."""

import gc
import math
from statistics import mean, stdev
from time import monotonic
import torch
from hl.checkpoint import Pause, check
from hl.data import load, write, fetch
from safetensors.torch import load_file
from sensors import inputs
from sensors02.training import atomic, predict
from sensors34 import SEEDS, TASKS, small, verified
from maps.data import WEIGHTS
from openaerialai.tracks.prepare import digest

NAME, SHA = WEIGHTS["seg"]
KINDS = {"lidar": TASKS["lidar"], "pan": (*TASKS["pan"], "resnet18")}


def jobs():
    lanes = [[], []]
    for i, seed in enumerate(SEEDS):
        for task, keys in KINDS.items():
            for j, key in enumerate(keys):
                lanes[(i + j) % 2].append((task, key, seed))
    return lanes


def validate_bank(bank, old, record):
    ready = load(bank / "ready.json")
    if (
        digest(bank / "ready.json") != record["cpu_sha256"]
        or ready["source"] != record["cpu_source"]
        or ready["version"] != "03"
        or load(old / "weights.json") != record["weights"]
    ):
        raise ValueError("Expected original Sensors03 CPU and training outputs")
    for task in KINDS:
        for field in ("labels", "counts"):
            if ready["tasks"][task][field] != record["tasks"][task][field]:
                raise ValueError("Changed data split or labels")
        for kind in TASKS[task]:
            name = f"42/{task}/{kind}/best.safetensors"
            if digest(old / name) != record["weights"][name]:
                raise ValueError("Modified parent " + name)


def prepare(out, deadline):
    path = out / NAME
    if not path.exists():
        fetch("https://download.pytorch.org/models/" + NAME, path, SHA, deadline)
    if digest(path) != SHA:
        raise ValueError("Invalid ImageNet weights")


def transfer(path, n):
    from torchvision.models import resnet18

    net = resnet18(weights=None)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.requires_grad_(False)
    net.layer4.requires_grad_(True)
    net.fc = torch.nn.Linear(net.fc.in_features, n)
    # Equivalent to replicating the standardized PAN channel three times.
    stem = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    stem.weight = torch.nn.Parameter(net.conv1.weight.sum(1, keepdim=True), requires_grad=False)
    net.conv1 = stem
    return net


def scores(z, y):
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite predictions")
    n = z.shape[1]
    m = (y * n + z.argmax(1)).bincount(minlength=n * n).reshape(n, n).cpu()
    tp = m.diag().double()
    return dict(
        accuracy=float(tp.sum() / len(y)),
        macro_f1=float((2 * tp / (m.sum(0) + m.sum(1)).clamp_min(1)).mean()),
        recall=(tp / m.sum(1).clamp_min(1)).tolist(),
        confusion=m.tolist(),
    )


def optimize(net, data, folder, cfg, deadline):
    x, y = data["train"]
    vx, vy = data["validation"]
    task = cfg["task"]
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"])
    path = folder / "resume.pt"
    best = folder / "best.safetensors"
    batch = cfg["batch"]
    counts = y.bincount().float()
    weights = (counts.max() / counts).sqrt().clamp(max=4)

    def evaluate():
        return scores(predict(net, vx, deadline, batch), vy)["macro_f1"]

    if path.exists():
        s = torch.load(path, map_location="cpu", weights_only=True)
        if s["config"] != cfg:
            raise ValueError("Incompatible resume")
        net.load_state_dict(s.pop("network"))
        opt.load_state_dict(s.pop("optimizer"))
        torch.set_rng_state(s.pop("rng"))
        cuda_rng = s.pop("cuda_rng")
        if x.is_cuda:
            torch.cuda.set_rng_state(cuda_rng)
        atomic(s["selected"], best)
    else:
        score = evaluate()
        if not math.isfinite(score):
            raise ValueError("Invalid initial F1")
        s = dict(
            config=cfg,
            initial=score,
            score=score,
            epoch=cfg["start"],
            chosen=cfg["start"],
            offset=0,
            history=[],
            selected={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        )
        atomic(s["selected"], best)

    last = monotonic()

    def save():
        nonlocal last
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                s,
                network=net.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if x.is_cuda else None,
            ),
            tmp,
        )
        tmp.replace(path)
        last = monotonic()

    try:
        while s["epoch"] < cfg["limit"] and s["epoch"] - s["chosen"] < cfg["patience"]:
            if "order" not in s:
                s["order"] = torch.randperm(len(y))
            # Keep ImageNet batch statistics fixed during partial fine tuning.
            net.train(cfg["kind"] != "resnet18")
            while s["offset"] < len(y):
                check(deadline)
                i = s["offset"]
                ids = s["order"][i : i + batch].to(x.device)
                a = x[ids]
                if task == "pan" and torch.rand(()) < 0.5:
                    a = a.flip(-1)
                opt.zero_grad(set_to_none=True)
                z = net(a)
                loss = torch.nn.functional.cross_entropy(z, y[ids], weight=weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                s["offset"] += len(ids)
                if monotonic() - last > 120:
                    save()
            score = evaluate()
            if not math.isfinite(score):
                raise ValueError("Nonfinite validation F1")
            s["epoch"] += 1
            s["history"].append(score)
            s["offset"] = 0
            del s["order"]
            atomic(net.state_dict(), folder / f"epoch-{s['epoch']:02d}.safetensors")
            if score > s["score"] or (cfg["kind"] == "resnet18" and s["epoch"] == 1):
                s.update(
                    score=score,
                    chosen=s["epoch"],
                    selected={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                )
                atomic(s["selected"], best)
            print(
                task,
                cfg["kind"],
                s["epoch"],
                "validation",
                round(score, 5),
                "best",
                s["chosen"],
                flush=True,
            )
            save()
    except Pause:
        save()
        raise
    net.load_state_dict(s.pop("selected"))
    return dict(s, sha256=digest(best), class_weights=weights.tolist())


def fit(task, kind, seed, folder, data, norm, old, out, record, deadline):
    row = record["tasks"][task]
    labels = row["labels"]
    n = len(labels)
    control = kind == "resnet18"
    if control:
        net = transfer(out / NAME, n)
        sha = SHA
    else:
        parent = old / "42" / task / kind
        meta = load(parent / "fit.json")
        sha = row["runs"]["42"][kind]["sha256"]
        if (
            meta["sha256"] != sha
            or meta["labels"] != labels
            or any(
                not torch.allclose(
                    torch.tensor(meta["normalization"][k]), torch.tensor(norm[k]), atol=1e-5
                )
                for k in norm
            )
        ):
            raise ValueError("Changed parent or normalization")
        net = small(task, kind, n)
        net.load_state_dict(load_file(str(parent / "best.safetensors")))
    net.to(data["train"][0].device)
    cfg = dict(
        task=task,
        kind=kind,
        seed=seed,
        parent=sha,
        start=0,
        limit=15,
        patience=6,
        batch=256 if task == "lidar" else 32,
        lr=0.0001 if control else 0.0003,
    )
    path = folder / "fit.json"
    if path.exists():
        report = load(path)
        if report["config"] != cfg or report["sha256"] != digest(folder / "best.safetensors"):
            raise ValueError("Changed fit")
        net.load_state_dict(load_file(str(folder / "best.safetensors")))
    else:
        report = optimize(net, data, folder, cfg, deadline)
        report.update(labels=labels, normalization=norm)
        write(path, report)
    logits = {k: predict(net, data[k][0], deadline, cfg["batch"]).cpu() for k in ("validation", "test")}
    atomic(logits, folder / "pred.safetensors")
    write(
        folder / "result.json",
        dict(
            validation=report["score"],
            initial=report["initial"],
            epoch=report["chosen"],
            sha256=report["sha256"],
            predictions=digest(folder / "pred.safetensors"),
            test=scores(logits["test"], data["test"][1].cpu()),
            parent=sha,
        ),
    )


def execute(bank, old, out, record, lane, device, deadline):
    queue = jobs()[lane]
    info = load(bank / "ready.json")["tasks"]
    progress = out / f"lane{lane}.json"
    try:
        for i, (task, kind, seed) in enumerate(queue):
            folder = out / str(seed) / task / kind
            folder.mkdir(exist_ok=True, parents=True)
            if (folder / "result.json").exists():
                verified(folder)
                continue
            write(progress, dict(done=i, total=len(queue), current=[task, kind, seed], complete=False))
            check(deadline)
            print("Lane", lane, i + 1, len(queue), task, kind, seed, flush=True)
            torch.manual_seed(seed)
            data, _, norm = inputs(bank / task, info[task], task, device, deadline)
            if any(
                y.cpu().bincount().tolist() != record["tasks"][task]["support"][k]
                for k, (_, y) in data.items()
            ):
                raise ValueError("Changed class counts")
            fit(task, kind, seed, folder, data, norm, old, out, record, deadline)
            verified(folder)
            del data
            gc.collect()
            torch.cuda.empty_cache()
        write(progress, dict(done=len(queue), total=len(queue), complete=True))
    except Pause:
        print("Paused lane", lane, flush=True)


def summarize(out, record):
    summary = {}
    weights = {}
    for task, kinds in KINDS.items():
        parent = record["tasks"][task]
        runs = {}
        for seed in SEEDS:
            rows = {}
            for kind in kinds:
                folder = out / str(seed) / task / kind
                rows[kind] = verified(folder)
                history = load(folder / "fit.json")["history"]
                for name in ["best", *(f"epoch-{i + 1:02d}" for i in range(len(history)))]:
                    path = folder / (name + ".safetensors")
                    weights[path.relative_to(out).as_posix()] = digest(path)
            winner = max(kinds, key=lambda k: rows[k]["validation"])
            runs[str(seed)] = dict(selected=winner, models=rows)
        baseline = parent["runs"]["42"]["router"]["test"]
        stats = {}
        for kind in (*kinds, "selected"):
            tests = [
                r["models"][r["selected"] if kind == "selected" else kind]["test"] for r in runs.values()
            ]
            stats[kind] = {}
            for metric in ("accuracy", "macro_f1"):
                vals = [t[metric] for t in tests]
                stats[kind][metric] = dict(
                    mean=mean(vals), sd=stdev(vals), delta_vs_03_router=mean(vals) - baseline[metric]
                )
        summary[task] = dict(labels=parent["labels"], runs=runs, stats=stats, baseline=baseline)
        print(task, stats["selected"], flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", summary)
