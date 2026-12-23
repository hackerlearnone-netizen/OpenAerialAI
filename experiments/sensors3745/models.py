"""Small multi-resolution models and matched controls."""

import torch
from torch import nn
from torch.nn import functional as F

# Group, input columns and label count. Temporal channels are chronological RGB.
SPECS = {
    "37-unet": ("urban", tuple(range(4)), 10),
    "38-balanced": ("urban", tuple(range(4)), 10),
    "39-optical": ("world", tuple(range(6)), 11),
    "39-all": ("world", tuple(range(9)), 11),
    "40-als": ("forest", tuple(range(3, 8)), 2),
    "40-gated": ("forest", tuple(range(8)), 2),
    "41-index": ("spectra", tuple(range(64)), None),
    "41-nm": ("spectra", tuple(range(64, 128)), None),
    "42-latest": ("change", (6, 7, 8), 2),
    "42-siamese": ("change", tuple(range(3, 9)), 2),
    "43-transformer": ("change", tuple(range(9)), 2),
}


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class UNet(nn.Module):
    def __init__(self, c, k):
        super().__init__()
        self.a = block(c, 16)
        self.b = block(16, 32)
        self.c = block(32, 64)
        self.d = block(96, 32)
        self.e = nn.Sequential(block(48, 16), nn.Conv2d(16, k, 1))

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(torch.cat([b, F.interpolate(c, size=b.shape[-2:])], 1))
        return self.e(torch.cat([a, F.interpolate(d, size=a.shape[-2:])], 1))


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


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.als = nn.Sequential(nn.Linear(5, 48), nn.SiLU())
        self.rgb = nn.Sequential(nn.Linear(3, 48), nn.SiLU())
        self.gate = nn.Linear(8, 48)
        self.head = nn.Linear(48, 2)

    def forward(self, x):
        return self.head(
            self.als(x[:, 3:]) + self.gate(x).sigmoid() * self.rgb(x[:, :3])
        )


def model(name, k):
    group, cols, _ = SPECS[name]
    if name == "40-gated":
        return Gate()
    if name in ("42-siamese", "43-transformer"):
        return Temporal(name == "43-transformer")
    if group in ("forest", "spectra"):
        return nn.Sequential(nn.Linear(len(cols), 48), nn.SiLU(), nn.Linear(48, k))
    return UNet(len(cols), k)
