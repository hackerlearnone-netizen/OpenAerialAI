"""Shared mechanics for independent L4 experiments. No test-driven selection."""

import json
import math
import re
from statistics import mean, stdev
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from openaerialai.adaptation.cache import HASHES, local_cache
from openaerialai.adaptation.models import FAMILY, registry
from openaerialai.environment_gpu import _deadline_guard, _write_json_atomic
from openaerialai.landcover_data import LABELS, SEED
from openaerialai.landcover_suite import GRID, _metrics, _paired
from openaerialai.tracks.common import autocast, predict, resident, restore, trainable
from openaerialai.tracks.prepare import digest, read
from openaerialai.tracks.spectral import spectral_data

DEVICE = "cuda:0"
SEEDS = tuple(range(SEED + 10, SEED + 15))


def setup(root, local, job, run_id, deadline, source):
    if job not in ("stability", "fusion", "screen", "benchmark") or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,48}", run_id
    ):
        raise ValueError("Unexpected job or run ID.")
    out = root / "studies-v2" / job / run_id
    out.mkdir(parents=True, exist_ok=True)
    bank = root / "tracks-v1" / "data"
    info = (
        json.loads((bank / ("A.json" if job == "stability" else "B.json")).read_text())
        if job != "benchmark"
        else {}
    )
    identity = dict(
        source=source,
        job=job,
        cache=info,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0),
    )
    manifest = out / "identity.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Changed source, data or runtime. Use a new run ID.")
    _write_json_atomic(manifest, identity)
    if job == "benchmark":
        local.mkdir(parents=True)
        return out, {}, {}
    if info["hashes"] != HASHES:
        raise ValueError("Unexpected source splits.")
    keys = {"stability": ["dino"], "fusion": ["dino", "terra"], "screen": ["terra"]}[job]
    rgb = local_cache(root / "cache", local, registry().select(FAMILY, keys), deadline)
    rgb["fresh"] = read(bank, "fresh", info["fresh"])
    ms = {}
    if job == "stability":
        rgb["external"] = read(bank, "external", info["external"])
    else:
        ms = resident(spectral_data(bank, info, rgb))
    return out, resident(rgb), ms


def augment(batch):
    # Orientation-preserving labels, random rotations and horizontal reflections.
    x = torch.rot90(batch, int(torch.randint(4, ()).item()), (-2, -1))
    return x.flip(-1) if torch.rand(()).item() < 0.5 else x


def fit(model, data, folder, deadline, *, seed, lr, epochs, batch=64, aug=False, calibrate=True):
    folder.mkdir(exist_ok=True, parents=True)
    config = dict(seed=seed, lr=lr, epochs=epochs, batch=batch, aug=aug, calibrate=calibrate)
    meta, path = folder / "fit.json", folder / "best.safetensors"
    if meta.exists():
        info = json.loads(meta.read_text())
        if info["config"] != config or info["sha256"] != digest(path):
            raise ValueError("Completed experiment differs. Use a new run ID.")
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
    gen = torch.Generator().manual_seed(seed)
    x, y = data["train"]
    vx, vy = data["validation"]
    start = monotonic()
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        total = 0
        for ids in torch.randperm(len(y), generator=gen).to(x.device).split(batch):
            _deadline_guard(deadline)
            opt.zero_grad(set_to_none=True)
            xb = x[ids]
            with autocast(xb):
                loss = F.cross_entropy(model(augment(xb) if aug else xb).float(), y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total = total + loss.detach() * len(ids)
        val = float(F.cross_entropy(predict(model, vx, deadline, batch), vy))
        if not math.isfinite(val):
            raise ValueError("Nonfinite validation NLL.")
        history.append([float(total / len(y)), val])
        if val < best:
            best, selected, state = val, epoch, trainable(model)
    restore(model, state)
    temp = 1.0
    if calibrate:
        cx, cy = data["calibration"]
        logits = predict(model, cx, deadline, batch)
        temp = min(GRID, key=lambda t: (float(F.cross_entropy(logits / t, cy)), abs(t - 1)))
    pending = folder / "tmp.safetensors"
    save_file(state, str(pending))
    pending.replace(path)
    info = dict(
        config=config,
        sha256=digest(path),
        epoch=selected,
        validation_nll=best,
        temperature=temp,
        seconds=monotonic() - start,
        history=history,
        trainable=sum(p.numel() for k, p in params),
    )
    _write_json_atomic(meta, info)
    print(folder.name, selected, "val NLL", round(best, 4), flush=True)
    return info


def scores(model, data, temp, deadline, batch=64):
    model.eval()
    return {
        n: (predict(model, x, deadline, batch) / temp).softmax(1).cpu()
        for n, (x, _) in data.items()
        if n in ("test", "fresh", "external", "policy")
    }


def metrics(probs, data, ref=None):
    result = {}
    for n, p in probs.items():
        y = data[n][1].cpu()
        row = _metrics(p, y, torch)
        if ref is not None:
            row["vs_rgb"] = _paired(p, ref[n], y)
        result[n] = row
    return result


def statistics(rows):
    if not rows:
        raise ValueError("No trials.")
    return {
        name: dict(mean=mean(v), sd=stdev(v) if len(v) > 1 else None, minimum=min(v), maximum=max(v))
        for name in rows[0]
        for v in [[r[name]["accuracy"] for r in rows]]
    }


def save(out, report, final=False):
    _write_json_atomic(out / ("summary.json" if final else "progress.json"), report)
    if final:
        print("Saved", out / "summary.json", flush=True)


def base_report(job):
    return dict(
        job=job,
        labels=LABELS,
        splits=HASHES,
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
    )
