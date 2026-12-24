"""Consume Z-scored RGB from the harness without a second ImageNet transform."""

from pathlib import Path

from arena.models import FP32Linear, encoder, tune
from safetensors.torch import load_file
from torch import nn

from openaerialai.tracks.common import restore
from openaerialai.tracks.prepare import digest

from . import KEYS


def restore_expert(root, checkpoint, expert, sha256):
    if expert not in KEYS or digest(Path(checkpoint)) != sha256:
        raise ValueError("Unknown or changed expert")
    key = expert.removesuffix("-lora")
    net, width = encoder(Path(root), key, float("inf"))
    tune(net, "lora")
    linear = FP32Linear if key == "convnext_t" else nn.Linear
    model = nn.Sequential(net, linear(width, 10))
    restore(model, load_file(str(checkpoint)))
    return model.eval().requires_grad_(False)
