"""An anchor-free detector with an optional contextual feature pyramid."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FCOS
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import batched_nms
from vision3.models import build


class Pyramid(nn.Module):
    out_channels = 256

    def __init__(self, base, attention):
        super().__init__()
        self.base = base
        if attention:
            self.position = nn.Conv2d(256, 256, 3, padding=1, groups=256)
            self.context = nn.TransformerEncoderLayer(
                256, 8, 512, dropout=0.0, batch_first=True, norm_first=True
            )
        else:
            self.context = None

    def forward(self, x):
        levels = self.base(x)
        del levels["0"]
        if self.context is not None:
            z = levels["3"]
            tokens = (z + self.position(z)).flatten(2).transpose(1, 2)
            delta = (self.context(tokens) - tokens).transpose(1, 2).reshape_as(z)
            for k, v in levels.items():
                levels[k] = v + F.interpolate(
                    delta, size=v.shape[-2:], mode="bilinear", align_corners=False
                )
        return levels


class Detector(nn.Module):
    def __init__(self, bank, kind):
        super().__init__()
        if kind not in ("fcos", "context"):
            raise ValueError(kind)
        base = build(bank, "drone", "tiny").backbone
        anchors = AnchorGenerator(((8,), (16,), (32,), (64,)), ((1.0,),) * 4)
        # Initialize the two detection heads identically before adding attention.
        pyramid = Pyramid(base, False)
        self.model = FCOS(
            pyramid,
            10,
            anchor_generator=anchors,
            min_size=768,
            max_size=768,
            score_thresh=0.01,
            detections_per_img=100,
        )
        if kind == "context":
            self.model.backbone = Pyramid(base, True)

    def forward(self, x, targets=None):
        if targets is not None:
            targets = [dict(t, labels=t["labels"] - 1) for t in targets]
        out = self.model(x, targets)
        if not self.training:
            for d in out:
                d["labels"] += 1
        return out


def starts(length, side=512, stride=384):
    if length < 1 or not 0 < stride <= side:
        raise ValueError("Invalid window")
    last = max(0, length - side)
    steps = max(1, (last + stride - 1) // stride)
    return [i * last // steps for i in range(steps + 1)] if last else [0]


@torch.inference_mode()
def detect(net, image, device, tiles, guard=lambda: None):
    """Keep the original CHW byte frame on host and move one window at a time."""
    h, w = image.shape[-2:]
    parts = []
    for y in starts(h) if tiles else [0]:
        for x in starts(w) if tiles else [0]:
            guard()
            patch = image[:, y : y + 512, x : x + 512] if tiles else image
            d = net(patch[None].to(device).float() / 255)[0]
            d["boxes"] += d["boxes"].new_tensor([x, y, x, y])
            parts.append(d)
    merged = {
        k: torch.cat([d[k] for d in parts]) for k in ("boxes", "labels", "scores")
    }
    ids = batched_nms(merged["boxes"], merged["scores"], merged["labels"], 0.5)[:100]
    return {k: v[ids].cpu().tolist() for k, v in merged.items()}
