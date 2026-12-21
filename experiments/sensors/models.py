"""Small trainable specialists with no running-statistic buffers."""

import torch
from torch import nn

EXPERTS = {
    "sar": ("cnn", "residual", "dilated"),
    "thermal": ("cnn", "residual", "dilated"),
    "temporal": ("conv1d", "gru", "transformer"),
}


class Block(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        d = 2 if kind == "dilated" else 1
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=d, dilation=d, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.skip = kind == "residual"

    def forward(self, x):
        y = self.net(x)
        return x + y if self.skip else y


class Sequence(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.encoder = nn.GRU(1, 48, batch_first=True, bidirectional=True)
        else:
            self.project = nn.Linear(1, 96)
            self.position = nn.Parameter(torch.randn(1, 46, 96) * 0.02)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(96, 4, 192, batch_first=True), 2
            )

    def forward(self, x):
        x = x.transpose(1, 2)
        if self.kind == "gru":
            _, h = self.encoder(x)
            return torch.cat((h[0], h[1]), 1)
        return self.encoder(self.project(x) + self.position).mean(1)


def model(task, kind, classes):
    if kind not in EXPERTS[task]:
        raise ValueError("Unknown expert")
    if task == "temporal":
        body = (
            Sequence(kind)
            if kind != "conv1d"
            else nn.Sequential(
                nn.Conv1d(1, 48, 5, padding=2),
                nn.GELU(),
                nn.Conv1d(48, 96, 5, padding=2),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(6),
                nn.Flatten(),
                nn.Linear(576, 96),
                nn.GELU(),
            )
        )
    else:
        channels = 2 if task == "sar" else 1
        layers = []
        for width in (24, 48, 96):
            stride = 4 if task == "thermal" and width == 24 else 2
            layers.extend(
                [
                    nn.Conv2d(channels, width, 5, stride=stride, padding=2, bias=False),
                    nn.GroupNorm(8, width),
                    nn.GELU(),
                    Block(width, kind),
                ]
            )
            channels = width
        body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    return nn.Sequential(body, nn.Linear(96, classes))
