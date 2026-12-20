"""Native spectral encoders and matched CNN controls for EuroSAT_MS."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from ..adaptation import Expert, Families
from ..adaptation.models import LowRank
from ..environment_gpu import _deadline_guard, _write_json_atomic
from ..landcover_suite import EXPERTS, _paired
from ..landcover_data import LABELS, SEED
from .common import DEVICE, prepare_job, resident, evaluate, fit, metrics, combinations_report, deliver
from .prepare import PRITHVI, digest, read

# Source TIFF order B01..B12,B8A. TerraMind uses B8A after B08. Prithvi uses narrow NIR.
S2 = (0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 10, 11)
HLS = (1, 2, 3, 12, 10, 11)


def prithvi(bank, kind):
    from terratorch.models.backbones import prithvi_vit as pv

    _, _, filename, sha = PRITHVI[kind]
    path = bank / filename
    if digest(path) != sha:
        raise ValueError("Prithvi identity mismatch.")
    factory = pv.prithvi_eo_v2_tiny_tl if kind == "tiny" else pv.prithvi_eo_v2_300
    model = factory(pretrained=False, num_frames=1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    clean = pv.checkpoint_filter_fn_vit(state, model, model.pretrained_bands, model.model_bands)
    model.load_state_dict(clean, strict=True)
    return model.eval().requires_grad_(False)


def terra(folder, deadline):
    from terratorch.registry import BACKBONE_REGISTRY

    module = EXPERTS["terra"]
    module._weight_identity(folder, deadline)
    model = BACKBONE_REGISTRY.build(
        "terramind_v1_tiny", pretrained=False, modalities=["S2L1C"], merge_method="mean", img_size=224
    )
    state = torch.load(folder / module.cfg.MODEL_FILENAME, map_location="cpu", weights_only=True)
    model.load_state_dict({k: state[k] for k in model.state_dict()}, strict=True)
    return model.eval().requires_grad_(False)


class Native(nn.Module):
    def __init__(self, encoder, key, pixels=112):
        super().__init__()
        self.encoder, self.key, self.pixels = encoder, key, pixels
        if key == "terra":
            from terratorch.models.backbones.terramind.model.terramind_register import (
                v1_pretraining_mean,
                v1_pretraining_std,
            )

            mean, std = v1_pretraining_mean["untok_sen2l1c@224"], v1_pretraining_std["untok_sen2l1c@224"]
            self.indices = S2
        else:
            from terratorch.models.backbones.prithvi_vit import PRITHVI_V2_MEAN, PRITHVI_V2_STD

            mean, std, self.indices = PRITHVI_V2_MEAN, PRITHVI_V2_STD, HLS
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        x = (x[:, self.indices].float() - self.mean) / self.std
        x = F.interpolate(x, size=(self.pixels, self.pixels), mode="bilinear", align_corners=False)
        out = self.encoder({"S2L1C": x} if self.key == "terra" else x)[-1]
        if self.key == "prithvi":
            out = out[:, 1:]
        return F.normalize(out.float().mean(1), dim=1)


def inject(module):
    layers = [m for n, m in module.named_modules() if isinstance(m, nn.Linear) and n.endswith(".qkv")]
    if not layers:
        raise RuntimeError("No fused attention projection.")
    for m in layers:
        parametrize.register_parametrization(m, "weight", LowRank(m.weight))


class Probe(nn.Module):
    def __init__(self, features, width=192):
        super().__init__()
        self.features = features
        self.head = nn.Linear(width, len(LABELS))

    def forward(self, x):
        return self.head(self.features(x))


class SpectralCNN(nn.Module):
    def __init__(self, train, visible=False):
        super().__init__()
        self.indices = (3, 2, 1) if visible else tuple(range(13))
        x = train[:, self.indices].float()
        std, mean = torch.std_mean(x, dim=(0, 2, 3), keepdim=True)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std.clamp_min(1))
        layers = []
        width = len(self.indices)
        for out in (32, 64, 128, 192):
            layers.extend(
                [nn.Conv2d(width, out, 3, stride=2, padding=1), nn.GroupNorm(8, out), nn.GELU()]
            )
            width = out
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        h = (x[:, self.indices].float() - self.mean) / self.std
        return self.blocks(h).mean((2, 3))


def spectral_family(cache, bank, train, deadline):
    db = Families()
    for key, load in [
        ("terra", lambda: Native(terra(cache / "terra", deadline), "terra")),
        ("prithvi", lambda: Native(prithvi(bank, "tiny"), "prithvi")),
        ("cnn", lambda: SpectralCNN(train)),
    ]:
        db.register("multispectral", Expert(key, load, lambda model, x: model(x)))
    return db.select("multispectral")


def smoke(root, bank, kind, deadline):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for key in ("terra", "prithvi") if kind == "tiny" else ("prithvi",):
        _deadline_guard(deadline)
        enc = terra(root / "cache" / "terra", deadline) if key == "terra" else prithvi(bank, kind)
        if kind == "tiny":
            inject(enc)
        else:
            enc.blocks[-1].requires_grad_(True)
        x = torch.randint(0, 5000, (1, 13, 64, 64))
        result = Native(enc, key)(x)
        if result.shape != (1, 192 if kind == "tiny" else 1024):
            raise RuntimeError("Unexpected feature width.")
        result[:, 0].sum().backward()
        if not any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
            for p in enc.parameters()
        ):
            raise ValueError("Missing spectral gradients.")
        del result, enc
        print("CPU gradient check", key, kind, flush=True)


def spectral_data(bank, info, rgb, large=False):
    data = {}
    for n, (_, labels) in rgb.items():
        x, y = read(bank, "ms_" + n, info["ms"][n])
        if not torch.equal(y, labels):
            raise ValueError("RGB and spectral labels disagree.")
        data[n] = (torch.cat([rgb[n][0].short(), x], 1) if large else x, y)
    return data


def run_b(root, local, run_id, deadline):
    bank, info, rgb, out = prepare_job(root, local, "B", run_id, deadline)
    data = resident(spectral_data(bank, info, rgb))
    report, scores = {"trials": {}, "selected": {}, "ms": info["ms"]}, {}
    for e in spectral_family(local, bank, data["train"][0], deadline):
        best = float("inf")
        for mode in ("all13", "visible") if e.name == "cnn" else ("frozen", "lora"):
            torch.manual_seed(SEED)
            tag = e.name + "-" + mode
            features = SpectralCNN(data["train"][0], True) if mode == "visible" else e.loader()
            if mode == "lora":
                inject(features)
            torch.manual_seed(SEED)
            model = Probe(features).to(DEVICE)
            meta = fit(
                model,
                data,
                out,
                tag,
                deadline,
                24 if e.name == "cnn" else 12,
                0.001 if e.name == "cnn" else 0.0005,
            )
            p = evaluate(model, data, meta["temperature"], deadline)
            report["trials"][tag] = dict(fit=meta, metrics=metrics(p, data))
            if mode == "visible":
                report["all13_vs_visible"] = {
                    n: _paired(scores["cnn"][n], v, data[n][1].cpu()) for n, v in p.items()
                }
            elif meta["validation_nll"] < best:
                best = meta["validation_nll"]
                report["selected"][e.name] = mode
                scores[e.name] = p
            _write_json_atomic(out / "progress.json", report)
            del model, features
    report["combinations"] = combinations_report(scores, data)
    deliver(out, report)
