"""Fixed expert menus and a maximum of three experts per sample."""

import torch
from sensors3745.models import UNet, block
from sensors4654 import models as prior
from torch import nn
from torch.nn import functional as F
from torchvision.models import swin_t
from torchvision.models.segmentation import fcn_resnet50

STAGES = {
    55: ("55-swin", "55-fcn"),
    56: ("56-rare",),
    57: ("57-fusion",),
    58: ("58-points",),
    59: ("59-nm", "59-shape"),
    60: ("60-early", "60-adapt"),
}
MENUS = {
    "urban": ("47-rare", "55-swin", "56-rare"),
    "world": ("39-all", "48-gate", "57-fusion"),
    "forest": ("32-als", "49-local", "58-points"),
    "spectra": ("41-nm", "50-jitter", "59-nm"),
    "hyper": ("50-control", "50-transfer", "59-shape"),
    "change": ("42-siamese", "43-transformer", "60-adapt"),
}
GROUP = {
    **prior.GROUP,
    **{n: g for g, names in MENUS.items() for n in names},
    "55-fcn": "urban",
    "60-early": "change",
}
NEW = {n for names in STAGES.values() for n in names}
CLASSES = prior.CLASSES


def columns(n):
    if n not in NEW:
        return prior.columns(n)
    if n == "55-fcn":
        return (0, 1, 2)
    if n == "58-points":
        return tuple(range(14, 110))
    if n == "59-nm":
        return tuple(range(64, 128))
    if n in ("60-early", "60-adapt"):
        return tuple(range(3, 9))
    return tuple(range(prior.CHANNELS[GROUP[n]]))


def rgb(x):
    return (
        x[:, :3] - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


class Frozen(nn.Module):
    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self


class Swin(Frozen):
    def __init__(self, path):
        super().__init__()
        net = swin_t(weights=None)
        if path is not None:
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.encoder = net.features[:6].requires_grad_(False)
        self.proj = nn.ModuleList([nn.Conv2d(c, 32, 1) for c in (96, 192, 384)])
        self.thermal = nn.Sequential(nn.Conv2d(1, 16, 5, 4, 2), nn.SiLU())
        self.head = nn.Sequential(block(112, 48), nn.Conv2d(48, 10, 1))

    def forward(self, x):
        z = rgb(x)
        parts = [self.thermal(x[:, 3:])]
        for i, layer in enumerate(self.encoder):
            z = layer(z)
            if i % 2:
                level = self.proj[i // 2](z.permute(0, 3, 1, 2))
                parts.append(
                    F.interpolate(
                        level, parts[0].shape[-2:], mode="bilinear", align_corners=False
                    )
                )
        return F.interpolate(
            self.head(torch.cat(parts, 1)),
            x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )


class FCN(Frozen):
    def __init__(self, path):
        super().__init__()
        net = fcn_resnet50(weights=None, weights_backbone=None, aux_loss=True)
        if path is not None:
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.encoder = net.backbone
        self.encoder.requires_grad_(False)
        self.features = nn.Sequential(
            *list(net.classifier.children())[:-1]
        ).requires_grad_(False)
        self.head = nn.Conv2d(512, 10, 1)

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()
        return self

    def forward(self, x):
        f = self.features(self.encoder(rgb(x))["out"])
        return F.interpolate(
            self.head(f), x.shape[-2:], mode="bilinear", align_corners=False
        )


class Points(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 64), nn.SiLU()
        )
        self.head = nn.Sequential(nn.Linear(128, 48), nn.SiLU(), nn.Linear(48, 2))

    def forward(self, x):
        f = self.local(x.reshape(-1, 32, 3))
        return self.head(torch.cat([f.amax(1), f.mean(1)], 1))


class Spectral(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(24, 32, 3, padding=1),
            nn.SiLU(),
            nn.AvgPool1d(4),
        )
        self.head = nn.Linear(512, k)

    def forward(self, x):
        dx = F.pad(x[:, 1:] - x[:, :-1], (1, 0))
        return self.head(self.conv(torch.stack([x, dx], 1)).flatten(1))


def build(n, path=None):
    if n in ("55-swin", "56-rare"):
        net = Swin(path)
        if n == "56-rare":
            net.encoder[-1].requires_grad_(True)
        return net
    if n == "55-fcn":
        return FCN(path)
    if n == "57-fusion":
        return prior.build("39-all")
    if n == "58-points":
        return Points()
    if n.startswith("59-"):
        return Spectral(CLASSES[GROUP[n]])
    if n == "60-adapt":
        return prior.build("42-siamese")
    if n == "60-early":
        return UNet(6, 2)
    return prior.build(n)


def logits(net, n, x):
    return net(x[:, list(columns(n))]) if n in NEW else prior.forward(net, n, x)
