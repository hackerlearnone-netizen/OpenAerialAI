"""Track C. One supervised paired fusion run after an independent L4 systems pilot."""

from time import monotonic
from statistics import median
import json

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from ..adaptation.models import registry, FAMILY
from ..environment_gpu import _deadline_guard, _write_json_atomic
from ..landcover_data import LABELS, SEED
from ..landcover_suite import GRID, _metrics, _paired
from .common import DEVICE, prepare_job, resident, trainable, restore, autocast, deliver
from .prepare import PRITHVI, digest, read
from .spectral import spectral_data, Native, prithvi

EPOCHS = 8
BATCH = 32
PROTOCOL = "fusion300-r1"


class Fusion(nn.Module):
    def __init__(self, cache, bank, deadline):
        super().__init__()
        self.expert = registry().select(FAMILY, ("dino",))[0]
        self.rgb = self.expert.loader(cache / "dino", torch.device(DEVICE), deadline)
        self.ms = Native(prithvi(bank, "large"), "prithvi", 224)
        from ..adaptation.models import _blocks

        for backbone, count in ((self.rgb, 2), (self.ms.encoder, 6)):
            blocks = _blocks(backbone)[1]
            for block in list(blocks)[-count:]:
                block.requires_grad_(True)
        self.head = nn.ModuleList([nn.Linear(n, len(LABELS)) for n in (384, 1024, 1408)])

    def forward(self, x):
        rgb = self.expert.feature_fn(self.rgb, x[:, :3])
        spectral = self.ms(x[:, 3:])
        return tuple(
            h(v).float() for h, v in zip(self.head, (rgb, spectral, torch.cat((rgb, spectral), 1)))
        )


def _step(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    with autocast(x):
        a, b, fused = model(x)
        loss = F.cross_entropy(fused, y) + 0.25 * (F.cross_entropy(a, y) + F.cross_entropy(b, y))
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def _pass(model, x, deadline):
    parts = []
    with torch.no_grad(), autocast(x):
        for xb in x.split(BATCH):
            _deadline_guard(deadline)
            parts.append(torch.stack(model(xb)))
    return torch.cat(parts, dim=1)


def _pilot(model, opt, x, y, deadline):
    timings = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(12):
        _deadline_guard(deadline)
        torch.cuda.synchronize()
        begin = monotonic()
        sl = slice(i * BATCH, (i + 1) * BATCH)
        _step(model, opt, x[sl], y[sl])
        torch.cuda.synchronize()
        if i >= 2:
            timings.append(monotonic() - begin)
    for module in (model.rgb, model.ms):
        if not any(p.grad is not None and p.grad.abs().max() > 0 for p in module.parameters()):
            raise RuntimeError("Fusion branch received no gradients.")
    return dict(
        seconds=timings,
        median_step=median(timings),
        peak_bytes=torch.cuda.max_memory_allocated(),
        projected_l4_training_seconds=median(timings) * EPOCHS * ((len(y) + BATCH - 1) // BATCH),
    )


def run_c(root, local, run_id, deadline, pilot):
    bank, info, rgb, out = prepare_job(root, local, "C", run_id, deadline)
    identity = dict(protocol=PROTOCOL, data=info, model=PRITHVI["large"][-1], batch=BATCH, epochs=EPOCHS)
    marker = out / "pilot.json"
    if not pilot and (not marker.exists() or json.loads(marker.read_text())["identity"] != identity):
        raise PermissionError("Matching L4 pilot required.")
    if (out / "summary.json").exists() or (out / "history.json").exists():
        raise ValueError("Experiment complete. Refusing duplicate training.")
    rgb["extra"] = read(bank, "extra", info["extra"])
    data = spectral_data(bank, info, rgb, True)
    del rgb
    data["train"] = tuple(torch.cat(pair) for pair in zip(data["train"], data.pop("extra")))
    data = resident(data)
    x, y = data["train"]
    if len(x) < 15000:
        raise ValueError("Expected the expanded spatial training set.")
    torch.manual_seed(SEED)
    model = Fusion(local, bank, deadline).to(DEVICE).eval()
    opt = torch.optim.AdamW(
        [
            {"params": model.head.parameters(), "lr": 0.002},
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if p.requires_grad and not n.startswith("head.")
                ],
                "lr": 0.00002,
            },
        ]
    )
    if pilot:
        result = _pilot(model, opt, x, y, deadline)
        _write_json_atomic(marker, dict(identity=identity, train_samples=len(y), **result))
        print("L4 pilot passed. Pilot updates discarded.", result, flush=True)
        return
    best, history = float("inf"), []
    path = out / "best.safetensors"
    vx, vy = data["validation"]
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(1, EPOCHS + 1):
        start = monotonic()
        losses = []
        for ids in torch.randperm(len(y), generator=gen).to(DEVICE).split(BATCH):
            _deadline_guard(deadline)
            losses.append(_step(model, opt, x[ids], y[ids]) * len(ids))
        val = float(F.cross_entropy(_pass(model, vx, deadline)[2], vy))
        if val < best:
            best, selected = val, epoch
            pending = out / "pending.safetensors"
            save_file(trainable(model), str(pending))
            pending.replace(path)
        history.append(
            dict(
                epoch=epoch,
                train_loss=float(sum(losses) / len(y)),
                val_nll=val,
                seconds=monotonic() - start,
            )
        )
        _write_json_atomic(out / "history.json", history)
        print(history[-1], flush=True)
        if deadline - monotonic() < 1.3 * history[-1]["seconds"] + 90:
            break
    restore(model, load_file(str(path)))
    cx, cy = data["calibration"]
    temps = [
        min(GRID, key=lambda t: float(F.cross_entropy(logits / t, cy)))
        for logits in _pass(model, cx, deadline)
    ]
    report = dict(
        identity=identity,
        train_samples=len(y),
        temperatures=temps,
        history=history,
        selected_epoch=selected,
        completed_epochs=len(history),
        sha256=digest(path),
        evaluation={},
    )
    for part in ("test", "fresh"):
        tx, ty = data[part]
        logits = _pass(model, tx, deadline)
        p = [(v / t).softmax(1).cpu() for v, t in zip(logits, temps)]
        report["evaluation"][part] = {
            name: dict(**_metrics(q, ty.cpu(), torch), vs_rgb=_paired(q, p[0], ty.cpu()))
            for name, q in zip(("rgb", "ms", "fusion"), p)
        }
    deliver(out, report)
