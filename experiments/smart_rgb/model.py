"""Consume Z-scored RGB from the harness without a second ImageNet transform."""

import os

import torch
from geo_eval_harness.models.interface import BenchModel
from hl.checkpoint import check
from torch.nn import functional as F

from .restore import restore_expert


class Frozen(BenchModel):
    def __init__(
        self,
        bands,
        *,
        root,
        checkpoint,
        expert,
        sha256,
        normalization="bandspec_zscore",
        **kwargs,
    ):
        super().__init__(bands=bands, normalization=normalization, **kwargs)
        self.net = restore_expert(root, checkpoint, expert, sha256)[0].net
        self.conv = expert == "convnext_t-lora"

    def _forward_patch_features(self, images):
        check(float(os.environ["SMART_RGB_END"]))
        with torch.autocast(images.device.type, enabled=False):
            x = images.float()
            z = (
                self.net(x)
                if self.conv
                else self.net(pixel_values=x).last_hidden_state[:, 0]
            )
            return F.normalize(z.float(), dim=1)
