"""Small supervised models with no mutable normalization buffers."""

import torch
from hl.seg import block
from sensors import model
from sensors913.models import Points
from sensors913.models import build as original
from sensors1417 import Recurrent
from torch import nn
from torch.nn import functional as F

KINDS = {
    "multi": ("tcn", "gru", "hybrid"),
    "pan": ("cnn", "dilated", "residual"),
    "lidar": ("profile", "multiscale", "attention"),
    "sar": ("local", "context", "unet"),
    "hyper": ("mlp", "spectral", "wide"),
}


class Water(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.first = block(2, 16)
        self.kind = kind
        if kind == "unet":
            self.deep = nn.Sequential(block(16, 32), block(32, 32))
            self.out = nn.Sequential(block(48, 16), nn.Conv2d(16, 2, 1))
        else:
            d = 3 if kind == "context" else 1
            self.out = nn.Sequential(
                nn.Conv2d(16, 16, 3, dilation=d, padding=d), nn.GELU(), nn.Conv2d(16, 2, 1)
            )

    def forward(self, x):
        z = self.first(x)
        if self.kind == "unet":
            u = self.deep(F.max_pool2d(z, 2))
            z = torch.cat(
                [z, F.interpolate(u, size=z.shape[2:], mode="bilinear", align_corners=False)], 1
            )
        return self.out(z)


class Profile(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(60, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, x):
        parts = []
        for n in (12, 48, 96):
            z = x[:, :, :n]
            parts.extend([z.amin(-1), z.amax(-1), z.mean(-1), z.std(-1)])
        return self.net(torch.cat(parts, 1))


def build(task, kind, n):
    if kind not in KINDS[task]:
        raise ValueError("Unknown specialist")
    if task == "multi":
        if kind == "tcn":
            return original(None, task, kind, 42, n)
        return Recurrent(n, kind == "hybrid")
    if task == "pan":
        return model("thermal", kind, n)
    if task == "lidar":
        return Profile() if kind == "profile" else Points(kind)
    if task == "sar":
        return Water(kind)
    if kind == "spectral":
        return nn.Sequential(
            nn.Flatten(1),
            nn.Unflatten(1, (1, 204)),
            nn.Conv1d(1, 32, 9, padding=4),
            nn.GELU(),
            nn.Conv1d(32, 32, 5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(12),
            nn.Flatten(),
            nn.Linear(384, n),
        )
    h = 128 if kind == "mlp" else 384
    return nn.Sequential(nn.Flatten(), nn.Linear(204, h), nn.GELU(), nn.Linear(h, n))
