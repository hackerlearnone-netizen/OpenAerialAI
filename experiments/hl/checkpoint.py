"""Portable single-GPU training state. A stop request is observed between optimizer updates."""

import math
import os
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from openaerialai.tracks.common import autocast, restore, trainable
from openaerialai.tracks.prepare import digest
from openaerialai_studies.engine import augment

from .data import load, write

INTERVAL = 180


class Pause(TimeoutError):
    pass


def check(deadline):
    marker = os.environ.get("HL_PAUSE")
    if monotonic() >= deadline or (marker and Path(marker).exists()):
        raise Pause("Time limit or stop request.")


@torch.no_grad()
def predict(model, x, deadline, batch=64):
    results = []
    with autocast(x):
        for part in x.split(batch):
            check(deadline)
            results.append(model(part).float())
    return torch.cat(results)


def train(model, opt, folder, deadline, *, config, count, device, loss_fn, validate, maximize=False,
          backward_step=None):
    """Save the exact permutation, next row, best model, Adam moments and RNGs."""
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "resume.pt"
    seed = config["seed"]
    gen = torch.Generator().manual_seed(seed)
    state = dict(
        config=config, count=count, epoch=0, offset=0, total=0.0, history=[], best=None, elapsed=0.0
    )
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != config or state["count"] != count:
            raise ValueError("Changed training configuration. Choose a new RUN_ID.")
        restore(model, state.pop("weights"))
        opt.load_state_dict(state.pop("optimizer"))
        gen.set_state(state.pop("generator"))
        torch.set_rng_state(state.pop("cpu_rng"))
        if device.type == "cuda":
            torch.cuda.set_rng_state(state.pop("cuda_rng"), device)
        print(
            "Restored",
            folder.name,
            "completed epochs",
            state["epoch"],
            "next row",
            state["offset"],
            flush=True,
        )
    started = last = monotonic()

    def checkpoint():
        nonlocal last
        tmp = folder / "resume.pt.tmp"
        payload = dict(
            state,
            weights=trainable(model),
            optimizer=opt.state_dict(),
            generator=gen.get_state(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            elapsed=state["elapsed"] + monotonic() - started,
        )
        torch.save(payload, tmp)
        tmp.replace(path)
        last = monotonic()
        print("Checkpoint saved", folder.name, state["epoch"], state["offset"], flush=True)

    try:
        while state["epoch"] < config["epochs"]:
            if "order" not in state:
                state["order"] = torch.randperm(count, generator=gen)
            order = state["order"].to(device)
            while state["offset"] < count:
                check(deadline)
                start = state["offset"]
                ids = order[start : start + config["batch"]]
                opt.zero_grad(set_to_none=True)
                if backward_step is None:
                    loss = loss_fn(ids)
                    loss.backward()
                else:
                    loss = backward_step(ids)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                state["total"] += float(loss.detach()) * len(ids)
                state["offset"] += len(ids)
                if monotonic() - last >= INTERVAL:
                    checkpoint()
            check(deadline)
            score = float(validate())
            if not math.isfinite(score):
                raise ValueError("Invalid validation score.")
            state["history"].append([state["total"] / count, score])
            state["epoch"] += 1
            if state["best"] is None or (score > state["best"] if maximize else score < state["best"]):
                state.update(best=score, chosen=state["epoch"], selected=trainable(model))
            state.update(offset=0, total=0.0)
            del state["order"]
    except Pause:
        checkpoint()
        raise
    if folder.name in ("K-benv2", "L-land", "L-burn"):
        checkpoint()
    restore(model, state["selected"])
    return dict(
        epoch=state["chosen"],
        score=state["best"],
        history=state["history"],
        seconds=state["elapsed"] + monotonic() - started,
    )


def fit(model, data, folder, deadline, *, seed, lr, epochs, batch=64, aug=False, calibrate=False):
    if calibrate:
        raise ValueError("Public fits do not use a calibration set.")
    config = dict(seed=seed, lr=lr, epochs=epochs, batch=batch, aug=aug, calibrate=False)
    meta, path = folder / "fit.json", folder / "best.safetensors"
    if meta.exists():
        info = load(meta)
        if info["config"] != config or info["sha256"] != digest(path):
            raise ValueError("Invalid completed fit.")
        restore(model, load_file(str(path)))
        return info
    torch.manual_seed(seed)
    model.eval()
    params = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": [p for k, p in params if k.startswith("head.")], "lr": 0.003},
            {"params": [p for k, p in params if not k.startswith("head.")], "lr": lr},
        ]
    )
    x, y = data["train"]
    vx, vy = data["validation"]

    def loss(ids):
        a = x[ids]
        with autocast(a):
            return F.cross_entropy(model(augment(a) if aug else a).float(), y[ids])

    result = train(
        model,
        opt,
        folder,
        deadline,
        config=config,
        count=len(y),
        device=x.device,
        loss_fn=loss,
        validate=lambda: F.cross_entropy(predict(model, vx, deadline, batch), vy),
    )
    tmp = folder / "best.tmp"
    save_file(trainable(model), str(tmp))
    tmp.replace(path)
    info = dict(
        config=config,
        sha256=digest(path),
        temperature=1.0,
        trainable=sum(p.numel() for _, p in params),
        **result,
    )
    info["validation_nll"] = info.pop("score")
    write(meta, info)
    (folder / "resume.pt").unlink(missing_ok=True)
    print(folder.name, "val NLL", round(info["validation_nll"], 4), flush=True)
    return info
