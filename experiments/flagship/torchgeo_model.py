"""Adapter for TorchGeo's frozen feature evaluator."""

from pathlib import Path

import torch
from geo_eval_harness.models.interface import BenchModel
from safetensors.torch import load_file
from torch.nn import functional as F

from openaerialai.tracks.common import restore
from openaerialai.tracks.prepare import digest

from .runner import make_model


class FlagshipRGB(BenchModel):
    """Use the project's UC Merced-adapted encoder and the harness's normalization."""

    def __init__(
        self,
        bands,
        *,
        root,
        checkpoint,
        sha256,
        normalization="bandspec_zscore",
        **kwargs,
    ):
        super().__init__(bands=bands, normalization=normalization, **kwargs)
        checkpoint = Path(checkpoint)
        if len(bands) != 3 or digest(checkpoint) != sha256:
            raise ValueError("Unexpected RGB bands or changed project checkpoint")
        # Only the head shape depends on label names. The probe consumes the encoder alone.
        model = make_model(Path(root), "ucmerced", range(21), "lora", float("inf"))
        restore(model, load_file(str(checkpoint)))
        self.encoder = model[0].net.eval().requires_grad_(False)

    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(pixel_values=images).last_hidden_state[:, 0]
        return F.normalize(features.float(), dim=1)
