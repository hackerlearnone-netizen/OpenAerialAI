"""Scale-specific detectors and paired-input segmentation networks."""

import torch
from hl.seg import block
from torch import nn
from torch.nn import functional as F


class Paired(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind in ("siamese", "gated"):
            self.left = block(3 if kind == "siamese" else 2, 16)
            if kind == "gated":
                self.right = block(4, 16)
                self.gate = nn.Conv2d(32, 16, 1)
        else:
            self.front = block(
                {"sar": 2, "optical": 4, "difference": 9, "early": 6}[kind], 16
            )
        self.down = nn.ModuleList([block(16, 32), block(32, 64), block(64, 96)])
        self.up = nn.ModuleList([block(160, 64), block(96, 32), block(48, 16)])
        self.head = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        if self.kind == "gated":
            a, b = self.left(x[:, :2]), self.right(x[:, 2:])
            g = self.gate(torch.cat([a, b], 1)).sigmoid()
            z = a * g + b * (1 - g)
        elif self.kind == "siamese":
            z = (self.left(x[:, :3]) - self.left(x[:, 3:])).abs()
        else:
            if self.kind == "sar":
                x = x[:, :2]
            if self.kind == "optical":
                x = x[:, 2:]
            if self.kind == "difference":
                x = torch.cat([x, (x[:, :3] - x[:, 3:]).abs()], 1)
            z = self.front(x)
        skips = []
        for layer in self.down:
            skips.append(z)
            z = layer(F.max_pool2d(z, 2))
        for layer, skip in zip(self.up, reversed(skips)):
            z = layer(
                torch.cat(
                    [
                        F.interpolate(
                            z, size=skip.shape[2:], mode="bilinear", align_corners=False
                        ),
                        skip,
                    ],
                    1,
                )
            )
        return self.head(z)


def dense_loss(logits, y):
    # Normalize over labeled pixels only, including for scenes without valid overlap.
    ce = F.cross_entropy(logits, y, ignore_index=255, reduction="sum") / (
        y != 255
    ).sum().clamp_min(1)
    p = logits.softmax(1)[:, 1] * (y != 255)
    return ce + 1 - (2 * (p * (y == 1)).sum() + 1) / (p.sum() + (y == 1).sum() + 1)
