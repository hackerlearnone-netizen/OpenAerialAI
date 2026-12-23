"""Sensors42 Temporal architecture for the Colab continuation."""

import torch
from torch import nn
from torch.nn import functional as F


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class Temporal(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.encoder = nn.Sequential(block(3, 16), nn.AvgPool2d(4))
        if attention:
            self.time = nn.Parameter(torch.randn(1, 3, 16) * 0.02)
            self.mix = nn.TransformerEncoderLayer(
                16, 4, 48, batch_first=True, dropout=0.0
            )
        else:
            self.mix = None
        self.head = nn.Sequential(block(32, 16), nn.Conv2d(16, 2, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        seq = self.encoder(x.reshape(-1, 3, h, w)).reshape(
            b, c // 3, 16, h // 4, w // 4
        )
        delta = (seq[:, -1] - seq[:, 0]).abs()
        last = seq[:, -1]
        if self.mix is not None:
            tokens = seq.permute(0, 3, 4, 1, 2).reshape(-1, 3, 16)
            last = (
                self.mix(tokens + self.time)[:, -1]
                .reshape(b, h // 4, w // 4, 16)
                .permute(0, 3, 1, 2)
            )
        return F.interpolate(
            self.head(torch.cat([last, delta], 1)),
            (h, w),
            mode="bilinear",
            align_corners=False,
        )
