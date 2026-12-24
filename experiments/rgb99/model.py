"""The frozen winner used in the pinned harness."""

import os

from flagship.torchgeo_model import FlagshipRGB
from hl.checkpoint import check

from . import pool, representations


class SelectedRGB(FlagshipRGB):
    def __init__(
        self,
        bands,
        *,
        representation,
        root,
        checkpoint,
        sha256,
        normalization="bandspec_zscore",
        **kwargs,
    ):
        super().__init__(
            bands,
            root=root,
            checkpoint=checkpoint,
            sha256=sha256,
            normalization=normalization,
            **kwargs,
        )
        self.representation = representation

    def _forward_patch_features(self, images):
        check(float(os.environ.get("RGB02_DEADLINE", "inf")))
        return pool(representations(self.encoder, images), self.representation)
