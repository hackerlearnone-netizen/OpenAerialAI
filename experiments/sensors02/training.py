"""Warm-start fits. Epoch numbers count from the imported best checkpoint."""

import math
from time import monotonic

import torch
from hl.checkpoint import Pause, check
from hl.data import load, write
from safetensors.torch import load_file, save_file
from sensors import metrics, model
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest


def atomic(weights, path):
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in weights.items()}, str(tmp))
    tmp.replace(path)


@torch.no_grad()
def predict(net, x, deadline, batch):
    net.eval()
    rows = []
    for part in x.split(batch):
        check(deadline)
        rows.append(net(part))
    return torch.cat(rows)


def objective(task, logits, y):
    if task == "thermal":
        return F.binary_cross_entropy_with_logits(logits, y)
    return F.cross_entropy(logits, y)


def optimize(net, data, folder, cfg, deadline):
    x, y = data["train"]
    vx, vy = data["validation"]
    task = cfg["task"]
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"])
    path = folder / "resume.pt"
    best = folder / "best.safetensors"
    batch = cfg["batch"]
    # Weighted BCE shifts optimal log odds. Add that offset only inside
    # training so the loaded head and evaluation stay in the original space.
    pos = None
    if task == "thermal":
        pos = ((len(y) - y.sum(0)) / y.sum(0).clamp_min(1)).sqrt().clamp(1, 4)

    def evaluate():
        return float(objective(task, predict(net, vx, deadline, batch), vy))

    if path.exists():
        s = torch.load(path, map_location="cpu", weights_only=True)
        if s["config"] != cfg:
            raise ValueError("Incompatible resume")
        net.load_state_dict(s.pop("network"))
        opt.load_state_dict(s.pop("optimizer"))
        torch.set_rng_state(s.pop("rng"))
        if x.is_cuda:
            torch.cuda.set_rng_state(s.pop("cuda_rng"))
        atomic(s["selected"], best)
    else:
        score = evaluate()
        if not math.isfinite(score):
            raise ValueError("Invalid initial loss")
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
            net.train()
            while s["offset"] < len(y):
                check(deadline)
                i = s["offset"]
                ids = s["order"][i : i + batch].to(x.device)
                a = x[ids]
                if task not in ("temporal",) and cfg["kind"] != "moco" and torch.rand(()) < 0.5:
                    a = a.flip(-1)
                opt.zero_grad(set_to_none=True)
                z = net(a)
                loss = (
                    objective(task, z, y[ids])
                    if pos is None
                    else F.binary_cross_entropy_with_logits(z + pos.log(), y[ids], pos_weight=pos)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                s["offset"] += len(ids)
                if monotonic() - last > 120:
                    save()
            score = evaluate()
            if not math.isfinite(score):
                raise ValueError("Nonfinite validation loss")
            s["epoch"] += 1
            s["history"].append(score)
            s["offset"] = 0
            del s["order"]
            if score < s["score"]:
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
    return dict(s, sha256=digest(best), positive_weights=pos.tolist() if pos is not None else None)


def fit(task, kind, folder, data, novel, labels, norm, parent, deadline):
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    x, _ = data["train"]
    if kind == "moco":
        net = torch.nn.Linear(2048, len(labels))
        start = 0
        sha = parent
    else:
        old = load(parent / "fit.json")
        start = old["epoch"]
        sha = old["sha256"]
        if old["labels"] != labels or any(
            not torch.allclose(torch.tensor(old["normalization"][k]), torch.tensor(norm[k]), atol=1e-5)
            for k in ("mean", "std")
        ):
            raise ValueError("Changed labels or input scaling")
        if digest(parent / "best.safetensors") != sha:
            raise ValueError("Modified parent")
        net = model(task, kind, len(labels))
        net.load_state_dict(load_file(str(parent / "best.safetensors")))
    net.to(x.device)
    cfg = dict(
        kind=kind,
        task=task,
        start=start,
        parent=sha,
        limit=40,
        patience=6,
        lr=0.001 if kind == "moco" else 0.0003,
        batch=64 if task == "thermal" else 128,
    )
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    if meta.exists():
        report = load(meta)
        if report["config"] != cfg or digest(best) != report["sha256"]:
            raise ValueError("Modified fit")
        net.load_state_dict(load_file(str(best)))
    else:
        report = optimize(net, data, folder, cfg, deadline)
        report.update(labels=labels, normalization=norm)
        write(meta, report)
    logits = {k: predict(net, data[k][0], deadline, cfg["batch"]).cpu() for k in ("validation", "test")}
    atomic(logits, folder / "pred.safetensors")
    scores = metrics(task, logits["test"], data["test"][1].cpu(), novel)
    write(
        folder / "result.json",
        dict(
            test=scores,
            validation_loss=report["score"],
            epoch=report["chosen"],
            sha256=report["sha256"],
            pred_sha=digest(folder / "pred.safetensors"),
            parent=sha,
        ),
    )
