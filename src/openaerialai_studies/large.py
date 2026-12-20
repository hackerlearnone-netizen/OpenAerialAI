"""L4 screening of pretrained TerraMind Base and Prithvi 300M. No B200 dispatch."""

import shutil
from statistics import median
from time import monotonic

import torch

from openaerialai.adaptation.cache import _fetch
from openaerialai.environment_gpu import _deadline_guard, _write_json_atomic
from openaerialai.landcover_data import SEED
from openaerialai.tracks.common import predict
from openaerialai.tracks.prepare import PRITHVI, _publish, digest, weight
from openaerialai.tracks.spectral import Native, Probe, inject, prithvi

from .engine import DEVICE, base_report, fit, metrics, save, scores

BASE = "TerraMind_v1_base.pt"
BASE_URL = (
    "https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base/resolve/fb96c70d0a5f68dcc44030b89cbfd8ec3fb0c67a/"
    + BASE
)
SHA = "83c3a0938067c83867a46e564443c2fa38383bf4f966d931b11cb025b847d7ec"
FILES = {"terra_base": (BASE, SHA), "prithvi_300": PRITHVI["large"][2:]}


def load_model(bank, key):
    from terratorch.registry import BACKBONE_REGISTRY

    if key == "terra_base":
        from terratorch.models.backbones.terramind.model.terramind_register import (
            checkpoint_filter_fn,
        )

        if digest(bank / BASE) != SHA:
            raise ValueError("Unverified TerraMind base.")
        encoder = BACKBONE_REGISTRY.build(
            "terramind_v1_base",
            pretrained=False,
            modalities=["S2L1C"],
            merge_method="mean",
            img_size=224,
        )
        raw = torch.load(bank / BASE, map_location="cpu", weights_only=True)
        encoder.load_state_dict(checkpoint_filter_fn(raw, encoder), strict=True)
        features = Native(encoder.eval().requires_grad_(False), "terra", 112)
        width = 768
    else:
        features = Native(prithvi(bank, "large"), "prithvi", 112)
        width = 1024
    inject(features)
    return Probe(features, width).eval()


def prepare_screen(root, local, deadline):
    bank = root / "studies-v2" / "weights"
    bank.mkdir(exist_ok=True, parents=True)
    if not (bank / BASE).exists():
        _fetch(BASE_URL, local / BASE, 1600 * 1024**2, SHA, deadline)
        _publish(local / BASE, bank / BASE)
    filename, sha = FILES["prithvi_300"]
    old = root / "tracks-v1" / "data" / filename
    if not (bank / filename).exists() and old.exists() and digest(old) == sha:
        _publish(old, bank / filename)
    weight(bank, local, "large", deadline)
    for key in FILES:
        _deadline_guard(deadline)
        model = load_model(bank, key)
        result = model(torch.randint(0, 4500, (1, 13, 64, 64)))
        result.square().mean().backward()
        if not any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
            for p in model.features.parameters()
        ):
            raise ValueError("Missing gradient in " + key)
        print("Large model CPU check OK", key, flush=True)
        del result, model
    _write_json_atomic(bank / "ready.json", FILES)


def screen(root, local, out, ms, deadline):
    report = base_report("screen")
    report["models"] = {}
    for key, (filename, sha) in FILES.items():
        shutil.copyfile(root / "studies-v2" / "weights" / filename, local / filename)
        _deadline_guard(deadline)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(SEED)
        model = load_model(local, key).to(DEVICE)
        meta = fit(model, ms, out / key, deadline, seed=SEED, lr=0.0003, epochs=6, batch=16)
        p = scores(model, ms, meta["temperature"], deadline, 16)
        timings = []
        for _ in range(4):
            torch.cuda.synchronize()
            start = monotonic()
            predict(model, ms["test"][0], deadline, 16)
            torch.cuda.synchronize()
            timings.append(monotonic() - start)
        report["models"][key] = dict(
            checkpoint=sha,
            fit=meta,
            metrics=metrics(p, ms),
            seconds=timings[1:],
            median_seconds=median(timings[1:]),
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        save(out, report)
        del model
    report["selected_by_validation"] = min(
        FILES, key=lambda k: report["models"][k]["fit"]["validation_nll"]
    )
    save(out, report, True)
