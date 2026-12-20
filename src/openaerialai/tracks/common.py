"""Shared bounded training, validation-only selection and aggregate reporting."""

from itertools import combinations
from time import monotonic
import json
import re
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from ..adaptation.cache import HASHES, local_cache
from ..adaptation.models import registry, FAMILY
from ..environment_gpu import _deadline_guard, _write_json_atomic
from ..environment_runtime import require_terra_runtime
from ..landcover_data import LABELS, SEED
from ..landcover_suite import GRID, _metrics
from .prepare import digest, read

DEVICE = "cuda:0"


def prepare_job(root, local, track, run_id, deadline):
    require_terra_runtime()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id) or track not in ("A", "B", "C"):
        raise ValueError("Unexpected experiment.")
    folder = root / "tracks-v1"
    bank = folder / "data"
    info = json.loads((bank / f"{track}.json").read_text())
    if info["hashes"] != HASHES:
        raise ValueError("Incompatible benchmark.")
    experts = registry().select(
        FAMILY, {"A": ("dino", "mobile", "terra"), "B": ("terra",), "C": ("dino",)}[track]
    )
    rgb = local_cache(root / "cache", local, experts, deadline)
    rgb["fresh"] = read(bank, "fresh", info["fresh"])
    if track == "A":
        rgb["external"] = read(bank, "external", info["external"])
    output = folder / track / run_id
    output.mkdir(parents=True, exist_ok=True)
    return bank, info, rgb, output


def autocast(x):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda)


def predict(model, x, deadline, batch=64):
    out = []
    with torch.no_grad(), autocast(x):
        for part in x.split(batch):
            _deadline_guard(deadline)
            out.append(model(part).float())
    return torch.cat(out)


def trainable(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def restore(model, state):
    if set(state) != {n for n, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Incompatible trainable checkpoint.")
    model.load_state_dict(state, strict=False)


def fit(model, data, out, tag, deadline, epochs, lr, seed=SEED, batch=64):
    """Reruns reuse completed checkpoints only for an identical protocol."""
    start = monotonic()
    folder = out / tag
    folder.mkdir(exist_ok=True)
    log, path = folder / "fit.json", folder / "best.safetensors"
    config = dict(protocol=1, tag=tag, epochs=epochs, lr=lr, seed=seed, batch=batch)
    if log.exists():
        meta = json.loads(log.read_text())
        if meta["config"] != config or digest(path) != meta["sha256"]:
            raise ValueError("Incompatible completed trial. Use another RUN_ID.")
        restore(model, load_file(str(path)))
        return meta
    groups = [
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head.")
            ],
            "lr": 0.003,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head.")
            ],
            "lr": lr,
        },
    ]
    optimizer = torch.optim.AdamW(groups)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x, y = data["train"]
    vx, vy = data["validation"]
    history, best = [], float("inf")
    for epoch in range(1, epochs + 1):
        model.eval()
        losses = []
        for idx in torch.randperm(len(y), generator=gen).to(x.device).split(batch):
            _deadline_guard(deadline)
            optimizer.zero_grad(set_to_none=True)
            with autocast(x):
                loss = F.cross_entropy(model(x[idx]).float(), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach() * len(idx))
        model.eval()
        val = float(F.cross_entropy(predict(model, vx, deadline, batch), vy))
        history.append([float(sum(losses) / len(y)), val])
        if val < best:
            state = trainable(model)
            best, selected = val, epoch
            save_file(state, str(folder / "pending.safetensors"))
            (folder / "pending.safetensors").replace(path)
        print(tag, epoch, round(val, 4), flush=True)
    restore(model, load_file(str(path)))
    cx, cy = data["calibration"]
    logits = predict(model, cx, deadline, batch)
    t = min(GRID, key=lambda t: (float(F.cross_entropy(logits / t, cy)), abs(t - 1)))
    meta = dict(
        config=config,
        sha256=digest(path),
        validation_nll=best,
        epoch=selected,
        temperature=t,
        train_validation_nll=history,
        seconds=monotonic() - start,
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    _write_json_atomic(log, meta)
    return meta


def evaluate(model, data, temp, deadline, batch=64):
    model.eval()
    return {
        n: (predict(model, x, deadline, batch) / temp).softmax(1).cpu()
        for n, (x, _) in data.items()
        if n not in ("train", "validation", "calibration")
    }


def metrics(scores, data):
    return {n: _metrics(p, data[n][1].cpu(), torch) for n, p in scores.items()}


def combinations_report(scores, data):
    report = {}
    for size in range(1, len(scores) + 1):
        for keys in combinations(scores, size):
            averaged = {n: sum(scores[k][n] for k in keys) / size for n in scores[keys[0]]}
            report["+".join(keys)] = metrics(averaged, data)
    return report


def resident(data):
    return {n: (x.to(DEVICE), y.to(DEVICE)) for n, (x, y) in data.items()}


def deliver(out, report):
    report.update(
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        labels=LABELS,
        seed=SEED,
        split_hashes=HASHES,
    )
    _write_json_atomic(out / "summary.json", report)
    print("Completed", out / "summary.json", flush=True)
