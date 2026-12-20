"""Gradient-enabled counterparts of the three fixed scene encoders."""
from functools import partial
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from . import Expert, Families
from ..landcover_suite import EXPERTS
from ..environment_spatial import _encoder

FAMILY = "satellite_rgb"
METHODS = ("frozen", "lora", "partial", "full")


def _load(key, folder, device, deadline):
    module = EXPERTS[key]
    module._weight_identity(folder, deadline)
    return _encoder("terramind" if key == "terra" else key, module, folder, torch, device, deadline)


def _features(key, encoder, x):
    x = F.interpolate(x.float(), size=(112, 112), mode="bilinear", align_corners=False)
    if key == "terra":
        mean, std = (87.271, 80.931, 66.667), (58.767, 47.663, 42.631)
    else:
        x = x / 255
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    x = (x - x.new_tensor(mean)[None, :, None, None]) / x.new_tensor(std)[None, :, None, None]
    if key == "terra":
        out = encoder({"RGB": x})[-1].mean(1)
    elif key == "dino":
        out = encoder(pixel_values=x).last_hidden_state[:, 0]
    else:
        out = encoder(x)
    return F.normalize(out.float(), dim=1)


def registry():
    families = Families()
    for key in ("dino", "mobile", "terra"):
        families.register(FAMILY, Expert(key, partial(_load, key), partial(_features, key)))
    return families


class LowRank(nn.Module):
    """Zero-initialized update for a linear or ungrouped pointwise convolution weight."""
    def __init__(self, weight, rank=8):
        super().__init__()
        self.a = nn.Parameter(weight.new_empty(rank, weight.shape[1]))
        self.b = nn.Parameter(weight.new_zeros(weight.shape[0], rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = 16 / rank

    def forward(self, weight):
        with torch.autocast(weight.device.type, enabled=False):
            return weight + (self.b @ self.a).reshape_as(weight) * self.scale


def _blocks(encoder):
    candidates = [(name, m) for name, m in encoder.named_modules()
                  if name.split(".")[-1] in {"blocks", "encoder", "layer", "layers"}
                  and isinstance(m, (nn.Sequential, nn.ModuleList)) and len(m) >= 2]
    if not candidates:
        raise ValueError("Cannot identify backbone stages for partial tuning.")
    return max(candidates, key=lambda pair: len(pair[1]))


def adapt(encoder, key, method):
    if method not in METHODS or key not in EXPERTS:
        raise ValueError("Unknown adaptation plan.")
    # Keep dropout off and batch-normalization running statistics fixed for fair comparisons.
    encoder.eval().requires_grad_(method == "full")
    targets = []
    if method == "partial":
        name, blocks = _blocks(encoder)
        for i in range(len(blocks)-2, len(blocks)):
            blocks[i].requires_grad_(True)
            targets.append(f"{name}.{i}")
    if method == "lora":
        for name, layer in list(encoder.named_modules()):
            if key == "mobile":
                match = (name.startswith("blocks.") and isinstance(layer, nn.Conv2d)
                         and layer.kernel_size == (1, 1) and layer.groups == 1
                         and ".se." not in name)
            else:
                match = isinstance(layer, nn.Linear) and name.split(".")[-1] in {
                    "query", "value", "q_proj", "v_proj", "qkv", "in_proj"}
            if match:
                parametrize.register_parametrization(layer, "weight", LowRank(layer.weight))
                targets.append(name)
    if method != "frozen" and not any(p.requires_grad for p in encoder.parameters()):
        raise ValueError(f"No trainable backbone parameters for {key}/{method}.")
    return targets


class Classifier(nn.Module):
    def __init__(self, expert, encoder, method, classes, width=None):
        super().__init__()
        self.expert = expert
        self.encoder = encoder
        self.targets = adapt(encoder, expert.name, method)
        self.head = nn.Linear(width or EXPERTS[expert.name].cfg.FEATURE_SIZE, classes)

    def forward(self, x):
        return self.head(self.expert.feature_fn(self.encoder, x))

    def tuned_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def restore(self, state):
        expected = {n for n, p in self.named_parameters() if p.requires_grad}
        if set(state) != expected:
            raise ValueError("Checkpoint does not match this model and tuning method.")
        self.load_state_dict(state, strict=False)
