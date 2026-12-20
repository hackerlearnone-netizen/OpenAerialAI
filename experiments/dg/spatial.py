"""D optimizes TerraMind Base. E pairs its selected recipe with DINOv2."""

from statistics import mean

import torch
from torch import nn
from torch.nn.utils import parametrize

from openaerialai.adaptation.models import FAMILY, LowRank, adapt, registry
from openaerialai.tracks.common import predict
from openaerialai.tracks.rgb import ranked
from openaerialai_studies.compare import conditional, policy
from openaerialai_studies.engine import (
    DEVICE,
    SEEDS,
    fit,
    metrics,
    save,
    scores,
    statistics,
)
from openaerialai_studies.large import load_model

PLANS = {
    "r8": (8, 3e-4, False),
    "r16": (16, 3e-4, False),
    "r32": (32, 3e-4, False),
    "r16-low": (16, 1e-4, False),
    "r16-high": (16, 6e-4, False),
    "r16-aug": (16, 3e-4, True),
    "partial": (0, 1e-5, False),
}


def base(local, rank, seed):
    torch.manual_seed(seed)
    model = load_model(local, "terra_base")
    encoder = model.features.encoder
    layers = [m for m in encoder.modules() if parametrize.is_parametrized(m, "weight")]
    if not layers:
        raise ValueError("No attention adapters.")
    for layer in layers:
        if rank:
            weight = layer.parametrizations.weight.original
            update = LowRank(weight, rank)
            update.scale = 2.0
            layer.parametrizations.weight[0] = update
        else:
            parametrize.remove_parametrizations(layer, "weight", leave_parametrized=False)
    if not rank:
        adapt(encoder, "terra", "partial")
    torch.manual_seed(seed)
    model.head.reset_parameters()
    return model.to(DEVICE)


def trial(local, out, ms, deadline, name, seed):
    rank, lr, aug = PLANS[name]
    model = base(local, rank, seed)
    meta = fit(
        model, ms, out / f"{name}-{seed}", deadline, seed=seed, lr=lr, epochs=12, batch=32, aug=aug
    )
    return model, meta


def best(groups):
    return min(groups, key=lambda n: mean(row["fit"]["validation_nll"] for row in groups[n]["runs"]))


def optimize(local, out, ms, deadline):
    report = {"groups": {}}
    for name in PLANS:
        group = report["groups"][name] = {"runs": []}
        for seed in SEEDS:
            model, meta = trial(local, out, ms, deadline, name, seed)
            p = scores(model, ms, meta["temperature"], deadline, 32)
            group["runs"].append(dict(seed=seed, fit=meta, metrics=metrics(p, ms)))
            save(out, report)
            del model
        group["accuracy"] = statistics([r["metrics"] for r in group["runs"]])
    report["selected"] = best(report["groups"])
    save(out, report, True)
    return report


class RGBFeatures(nn.Module):
    def __init__(self, encoder, fn):
        super().__init__()
        self.encoder = encoder
        self.fn = fn

    def forward(self, x):
        return self.fn(self.encoder, x)


class Head(nn.Module):
    def __init__(self, width, classes, hidden=False):
        super().__init__()
        self.head = (
            nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, classes))
            if hidden
            else nn.Linear(width, classes)
        )

    def forward(self, x):
        return self.head(x)


def paired_metrics(probs, ms, ref):
    rows = metrics(probs, ms, ref)
    for row in rows.values():
        row["vs_terra_base"] = row.pop("vs_rgb")
    return rows


def fuse(local, out, rgb, ms, deadline, selected):
    report = dict(selected=selected, runs=[])
    e = registry().select(FAMILY, ["dino"])[0]
    for seed in SEEDS:
        s, meta = trial(local, out.parent / "D", ms, deadline, selected, seed)
        d = ranked(e, e.loader(local / "dino", torch.device(DEVICE), deadline), 16, seed).to(DEVICE)
        dm = fit(d, rgb, out / f"rgb-{seed}", deadline, seed=seed, lr=5e-4, epochs=12)

        def spectral(x):
            return (predict(s, x, deadline, 32) / meta["temperature"]).softmax(1)

        def visible(x):
            return (predict(d, x, deadline) / dm["temperature"]).softmax(1)

        w, (t, alpha) = policy(spectral(ms["policy"][0]), visible(rgb["policy"][0]), ms["policy"][1])
        results = dict(
            seed=seed,
            spectral_weight=w,
            threshold=t,
            conditional_weight=alpha,
            calls={},
            methods={},
            fits={"rgb": dm, "spectral": meta},
        )
        ref = {}
        for k in ("test", "fresh"):
            a = spectral(ms[k][0])
            x = rgb[k][0]
            b = visible(x)
            c, calls = conditional(a, x, visible, t, alpha)
            results["calls"][k] = calls
            ref[k] = a.cpu()
            for key, p in {
                "spectral": a,
                "rgb": b,
                "pair": (a + b) / 2,
                "weighted": w * a + (1 - w) * b,
                "conditional": c,
            }.items():
                results["methods"].setdefault(key, {})[k] = paired_metrics({k: p.cpu()}, ms, ref)[k]
        data = {
            k: (
                torch.cat(
                    [
                        predict(s.features, x, deadline, 32),
                        predict(RGBFeatures(d.encoder, d.expert.feature_fn), rgb[k][0], deadline),
                    ],
                    1,
                ),
                y,
            )
            for k, (x, y) in ms.items()
        }
        for key in ("linear", "mlp"):
            torch.manual_seed(seed)
            head = Head(data["train"][0].shape[1], 10, key == "mlp").to(DEVICE)
            fit_info = fit(head, data, out / f"{key}-{seed}", deadline, seed=seed, lr=0.003, epochs=12)
            results["fits"][key] = fit_info
            p = scores(head, data, fit_info["temperature"], deadline)
            results["methods"][key] = paired_metrics({k: p[k] for k in ref}, ms, ref)
        report["runs"].append(results)
        save(out, report)
        del data
    report["accuracy"] = {
        key: statistics([r["methods"][key] for r in report["runs"]])
        for key in report["runs"][0]["methods"]
    }
    save(out, report, True)
    return report
