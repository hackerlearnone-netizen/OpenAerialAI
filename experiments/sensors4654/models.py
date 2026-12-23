"""Candidates consume the original prepared channel order."""

import torch
from sensors3745.models import SPECS, block
from sensors3745.models import model as previous
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

CANDIDATES = {
    "urban": ("29-fusion", "37-unet", "38-balanced", "46-resnet", "47-rare"),
    "world": ("39-optical", "39-all", "48-gate"),
    "forest": ("32-als", "40-als", "40-gated", "49-local"),
    "spectra": ("41-index", "41-nm", "50-jitter"),
    "hyper": ("50-control", "50-transfer"),
    "change": ("42-latest", "42-siamese", "43-transformer", "51-refine"),
}
GROUP = {n: g for g, ns in CANDIDATES.items() for n in ns}
CLASSES = {"urban": 10, "world": 11, "forest": 2, "spectra": 5, "hyper": 4, "change": 2}
CHANNELS = {
    "urban": 4,
    "world": 9,
    "forest": 8,
    "spectra": 128,
    "hyper": 64,
    "change": 9,
}


class Urban(nn.Module):
    def __init__(self, weights):
        super().__init__()
        net = resnet18(weights=None)
        if weights:
            net.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.low = nn.Sequential(net.maxpool, net.layer1)
        self.high = nn.Sequential(net.layer2, net.layer3)
        self.heat = nn.Sequential(nn.Conv2d(1, 16, 5, 4, 2), nn.SiLU())
        self.head = nn.Sequential(block(336, 48), nn.Conv2d(48, 10, 1))
        for layer in [self.stem, self.low, self.high]:
            layer.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.stem.eval()
        self.low.eval()
        self.high.eval()
        return self

    def forward(self, x):
        rgb = (
            x[:, :3] - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        a = self.low(self.stem(rgb))
        b = F.interpolate(
            self.high(a), size=a.shape[-2:], mode="bilinear", align_corners=False
        )
        z = self.head(torch.cat([a, b, self.heat(x[:, 3:])], 1))
        return F.interpolate(z, x.shape[-2:], mode="bilinear", align_corners=False)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.opt = previous("39-optical", 11).requires_grad_(False)
        self.all_bands = previous("39-all", 11).requires_grad_(False)
        self.gate = nn.Sequential(
            nn.Conv2d(31, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1), nn.Sigmoid()
        )

    def forward(self, x):
        a, b = self.opt(x[:, :6]), self.all_bands(x)
        w = self.gate(torch.cat([a, b, x], 1))
        return a * (1 - w) + w * b


class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.pair = previous("42-siamese", 2)
        self.delta = nn.Sequential(block(11, 16), nn.Conv2d(16, 2, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x):
        pair = x[:, 3:]
        z = self.pair(pair)
        return z + self.delta(
            torch.cat([pair, (pair[:, 3:] - pair[:, :3]).abs(), z], 1)
        )


LEGACY = {"29-fusion": (29, "fusion"), "32-als": (32, "als")}


def build(name, weights=None):
    if name in LEGACY:
        from frontier.sensors import model

        return model(*LEGACY[name])
    if name in SPECS:
        return previous(name, CLASSES[GROUP[name]])
    if name in ("46-resnet", "47-rare"):
        return Urban(weights)
    if name == "48-gate":
        return Fusion()
    if name == "49-local":
        return nn.Sequential(nn.Linear(14, 64), nn.SiLU(), nn.Linear(64, 2))
    if name == "51-refine":
        return Refine()
    if name == "50-jitter":
        return previous("41-nm", 5)
    if name in CANDIDATES["hyper"]:
        return nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4))
    raise ValueError(name)


def columns(name):
    if name == "32-als":
        return tuple(range(3, 8))
    if name in SPECS:
        return SPECS[name][1]
    if name == "50-jitter":
        return tuple(range(64, 128))
    if name == "49-local":
        return tuple(range(14))
    if name == "51-refine":
        return tuple(range(3, 9))
    return tuple(range(CHANNELS[GROUP[name]]))


def forward(net, name, x):
    if name == "51-refine":
        return net(x)
    return net(x[:, list(columns(name))])


# Several candidates can be screened, but at most three run together.
BLEND = {
    **CANDIDATES,
    "urban": ("29-fusion", "46-resnet", "47-rare"),
    "forest": ("32-als", "40-gated", "49-local"),
    "change": ("42-latest", "42-siamese", "51-refine"),
}
