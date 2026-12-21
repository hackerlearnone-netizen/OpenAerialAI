"""Nine compact experts and two transfer branches."""

import torch
from safetensors.torch import load_file
from sensors import model
from sensors02 import backbone
from torch import nn

from openaerialai.tracks.prepare import digest

TASKS = {
    "hyper": ("mlp", "spectral", "wide"),
    "lidar": ("pointnet", "local", "flat"),
    "pan": ("cnn", "residual", "dilated"),
}
NAMES = {"hyper": "hyperspectral", "lidar": "lidar", "pan": "panchromatic"}


class Pool(nn.Module):
    def forward(self, x):
        return torch.cat([x.mean(2), x.amax(2)], 1)


def small(task, kind, n):
    if task == "pan":
        return model("thermal", kind, n)
    if kind in ("mlp", "flat"):
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(103 if task == "hyper" else 96, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, n),
        )
    if task == "hyper":
        k = 5 if kind == "spectral" else 13
        return nn.Sequential(
            nn.Unflatten(1, (1, 103)),
            nn.Conv1d(1, 32, k, padding=k // 2),
            nn.GELU(),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(12),
            nn.Flatten(),
            nn.Linear(768, n),
        )
    k = 1 if kind == "pointnet" else 3
    return nn.Sequential(
        nn.Conv1d(3, 48, k, padding=k // 2),
        nn.GELU(),
        nn.Conv1d(48, 64, 1),
        nn.GELU(),
        Pool(),
        nn.Linear(128, n),
    )


class Normalize(nn.Module):
    def forward(self, x):
        return nn.functional.normalize(x, dim=1)


def continued(task, kind, bank, old, record):
    folder = old / task / kind
    row = record["tasks"][task]["experts"][kind]
    if digest(folder / "best.safetensors") != row["sha256"]:
        raise ValueError("Incorrect Sensors02 weights")
    net = (
        nn.Linear(2048, 10)
        if kind == "moco"
        else model(task, kind, {"sar": 10, "thermal": 4, "temporal": 24}[task])
    )
    net.load_state_dict(load_file(str(folder / "best.safetensors")))
    if kind == "moco":
        # Full backbone gradients with fixed batch-normalization statistics.
        return nn.Sequential(backbone(bank / "moco.pth").requires_grad_(True), Normalize(), net)
    return net


def detector(bank):
    from maps.models import build
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    net = build("drone", bank)
    net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 5)
    return net
