"""Reproduce rank effects and measure paired RGB/spectral complementarity."""

import json
from itertools import product
from statistics import median
from time import monotonic

import torch
from safetensors.torch import load_file
from torch import nn

from openaerialai.adaptation.models import FAMILY, registry
from openaerialai.landcover_data import SEED
from openaerialai.tracks.common import predict, restore
from openaerialai.tracks.prepare import digest
from openaerialai.tracks.rgb import ranked
from openaerialai.tracks.spectral import Native, Probe, inject, terra

from .engine import DEVICE, SEEDS, base_report, fit, metrics, save, scores, statistics


def stability(out, local, data, deadline):
    expert = registry().select(FAMILY, ["dino"])[0]
    report = base_report("stability")
    report["groups"] = {}
    for rank, lr, aug in [(r, 5e-4, False) for r in (8, 16, 32)] + [
        (16, 2e-4, False),
        (16, 1e-3, False),
        (16, 5e-4, True),
    ]:
        name = f"r{rank}-lr{lr}-aug{int(aug)}"
        trials = report["groups"][name] = {}
        predictions = []
        for seed in SEEDS:
            enc = expert.loader(local / "dino", torch.device(DEVICE), deadline)
            model = ranked(expert, enc, rank, seed).to(DEVICE)
            meta = fit(
                model, data, out / f"{name}-{seed}", deadline, seed=seed, lr=lr, epochs=12, aug=aug
            )
            p = scores(model, data, meta["temperature"], deadline)
            trials[str(seed)] = dict(fit=meta, metrics=metrics(p, data))
            predictions.append(p)
            save(out, report)
            del model, enc
        trials["accuracy"] = statistics([trials[str(s)]["metrics"] for s in SEEDS])
        trials["ensemble"] = metrics(
            {k: torch.stack([p[k] for p in predictions]).mean(0) for k in predictions[0]}, data
        )
        print(name, trials["accuracy"], flush=True)
    save(out, report, True)


def find_runs(root, a, b):
    def locate(job, run, tags):
        parent = root / "tracks-v1" / job
        options = list(parent.iterdir()) if run == "auto" else [parent / run]
        candidates = [
            p
            for p in options
            if all(
                (p / t / "fit.json").is_file() and (p / t / "best.safetensors").is_file() for t in tags
            )
        ]
        if len(candidates) != 1:
            raise ValueError(f"Choose the original {job} run ID containing {tags}.")
        return candidates[0]

    return locate("A", a, [f"dino-r16-s{SEED + i}" for i in range(3)]), locate("B", b, ["terra-lora"])


def checkpoint(path, tag, model=None):
    folder = path / tag
    meta = json.loads((folder / "fit.json").read_text())
    file = folder / "best.safetensors"
    if meta["config"]["tag"] != tag or meta["sha256"] != digest(file):
        raise ValueError("Unverified original checkpoint.")
    if model is not None:
        restore(model, load_file(str(file)))
    return meta


def policy(a, b, y):
    """Fit mixture weights by policy NLL and a conditional rule by policy accuracy/calls."""
    eps = 1e-12
    weights = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    w = min(
        weights,
        key=lambda v: float(nn.functional.nll_loss((v * a + (1 - v) * b).clamp_min(eps).log(), y)),
    )
    options = []
    for threshold, alpha in product((0.0, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99), weights[:-1]):
        mask = a.amax(1) < threshold
        p = torch.where(mask[:, None], alpha * a + (1 - alpha) * b, a)
        options.append((-int((p.argmax(1) == y).sum()), int(mask.sum()), threshold, alpha))
    return w, min(options)[2:]


def conditional(a, x, secondary, threshold, alpha):
    mask = a.amax(1) < threshold
    p = a.clone()
    if mask.any():
        p[mask] = alpha * a[mask] + (1 - alpha) * secondary(x[mask])
    return p, int(mask.sum())


class Joint(nn.Module):
    def __init__(self, dino, s2, hidden):
        super().__init__()
        self.dino = dino.encoder
        self.s2 = s2.features
        self.feature = dino.expert.feature_fn
        self.head = (
            nn.Sequential(nn.Linear(576, 128), nn.GELU(), nn.Linear(128, 10))
            if hidden
            else nn.Linear(576, 10)
        )

    def forward(self, x):
        f = torch.cat((self.feature(self.dino, x[:, :3]), self.s2(x[:, 3:])), dim=1)
        return self.head(f)


def fusion(root, out, local, rgb, ms, deadline, a, b):
    prior_a, prior_b = find_runs(root, a, b)
    expert = registry().select(FAMILY, ["dino"])[0]
    paired = {k: (torch.cat([x.short(), ms[k][0]], 1), y) for k, (x, y) in rgb.items()}
    report = base_report("fusion")
    report["seeds"] = {}
    for seed in range(SEED, SEED + 3):
        dino = ranked(
            expert, expert.loader(local / "dino", torch.device(DEVICE), deadline), 16, seed
        ).to(DEVICE)
        s2 = Probe(Native(terra(local / "terra", deadline), "terra"))
        inject(s2.features)
        s2.to(DEVICE)
        dm = checkpoint(prior_a, f"dino-r16-s{seed}", dino)
        sm = checkpoint(prior_b, "terra-lora", s2)
        dino.eval()
        s2.eval()

        def first(x):
            return (predict(dino, x, deadline) / dm["temperature"]).softmax(1)

        def second(x):
            return (predict(s2, x, deadline) / sm["temperature"]).softmax(1)

        w, (t, alpha) = policy(first(rgb["policy"][0]), second(ms["policy"][0]), rgb["policy"][1])
        results = report["seeds"][str(seed)] = dict(
            weight_rgb=w,
            threshold=t,
            conditional_rgb_weight=alpha,
            dino_hash=dm["sha256"],
            terra_hash=sm["sha256"],
            methods={},
            calls={},
            timings={},
        )
        rgb_scores = {}
        for k in ("test", "fresh"):
            x, z = rgb[k][0], ms[k][0]
            jobs = {
                "rgb": lambda: (first(x), 0),
                "pair": lambda: ((first(x) + second(z)) / 2, len(z)),
                "conditional": lambda: conditional(first(x), z, second, t, alpha),
            }
            elapsed = {key: [] for key in jobs}
            preds = {}
            for step in range(6):
                names = list(jobs)
                i = step % len(names)
                for method in names[i:] + names[:i]:
                    torch.cuda.synchronize()
                    start = monotonic()
                    pred, calls = jobs[method]()
                    torch.cuda.synchronize()
                    if step:
                        elapsed[method].append(monotonic() - start)
                    else:
                        preds[method] = pred.cpu()
                        if method == "conditional":
                            results["calls"][k] = calls
            results["timings"][k] = {m: median(ts) for m, ts in elapsed.items()}
            preds["spectral"] = second(z).cpu()
            preds["weighted"] = w * preds["rgb"] + (1 - w) * preds["spectral"]
            rgb_scores[k] = preds["rgb"]
            for name, p in preds.items():
                results["methods"].setdefault(name, {})[k] = metrics({k: p}, rgb, rgb_scores)[k]
        save(out, report)
        for mode in ("features", "mlp", "joint_lora"):
            torch.manual_seed(seed)
            model = Joint(dino, s2, mode != "features").to(DEVICE)
            for n, p in model.named_parameters():
                p.requires_grad_(
                    n.startswith("head.")
                    or (mode == "joint_lora" and ".parametrizations." in n and n.endswith((".a", ".b")))
                )
            if mode == "joint_lora" and not all(
                any(p.requires_grad for p in enc.parameters()) for enc in (model.s2, model.dino)
            ):
                raise RuntimeError("Missing adapter on one branch.")
            meta = fit(
                model, paired, out / f"{mode}-{seed}", deadline, seed=seed, lr=1e-4, epochs=8, batch=32
            )
            p = scores(model, paired, meta["temperature"], deadline, 32)
            results["methods"][mode] = metrics({k: p[k] for k in rgb_scores}, rgb, rgb_scores)
            results[mode] = meta
            save(out, report)
    report["accuracy"] = {
        m: statistics([r["methods"][m] for r in report["seeds"].values()]) for m in results["methods"]
    }
    save(out, report, True)
