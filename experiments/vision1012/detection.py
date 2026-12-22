"""VisDrone tile coordinates and validation-only operating point selection."""

import torch
from torch import nn
from torchvision.models.detection import RetinaNet
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import batched_nms, box_iou
from vision3.models import build


class Detector(nn.Module):
    def __init__(self, bank, kind):
        super().__init__()
        model = build(bank, "drone", "tiny")
        self.retina = kind == "retina"
        if self.retina:
            anchors = AnchorGenerator(
                tuple((s,) for s in (6, 12, 24, 48, 96)), ((0.5, 1.0, 2.0),) * 5
            )
            model = RetinaNet(
                model.backbone,
                10,
                min_size=768,
                max_size=768,
                anchor_generator=anchors,
                score_thresh=0.01,
                detections_per_img=100,
            )
        self.model = model

    def forward(self, x, targets=None):
        if self.retina and targets is not None:
            targets = [dict(t, labels=t["labels"] - 1) for t in targets]
        out = self.model(x, targets)
        if self.retina and not self.training:
            for d in out:
                d["labels"] += 1
        return out


def tiled(net, image):
    parts = []
    for y in (0, 160):
        for x in (0, 160):
            d = net(image[None, :, y : y + 352, x : x + 352])[0]
            d["boxes"] += image.new_tensor([x, y, x, y])
            parts.append(d)
    merged = {
        k: torch.cat([d[k] for d in parts]) for k in ("boxes", "scores", "labels")
    }
    keep = batched_nms(merged["boxes"], merged["scores"], merged["labels"], 0.5)[:100]
    return {k: v[keep] for k, v in merged.items()}


def curve(rows, preds):
    events = []
    total = small = 0
    for row, d in zip(rows, preds, strict=True):
        gt = torch.tensor(row["boxes"], dtype=torch.float32).reshape(-1, 5)
        tiny = (gt[:, 3] - gt[:, 1]) * (gt[:, 4] - gt[:, 2]) < 1024
        total += len(gt)
        small += int(tiny.sum())
        iou = box_iou(
            torch.tensor(d["boxes"], dtype=torch.float32).reshape(-1, 4), gt[:, 1:]
        )
        for j in sorted(range(len(iou)), key=lambda j: -d["scores"][j]):
            match = (gt[:, 0] == d["labels"][j]) & (iou[j] >= 0.5)
            hit = bool(match.any())
            if hit:
                idx = int((iou[j] * match).argmax())
                iou[:, idx] = 0
            events.append((d["scores"][j], hit, hit and bool(tiny[idx])))
    out = {}
    for t in (
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    ):
        kept = [e for e in events if e[0] >= t]
        tp = sum(e[1] for e in kept)
        fp = len(kept) - tp
        out[t] = {
            "precision": tp / max(len(kept), 1),
            "recall": tp / max(total, 1),
            "small_recall": sum(e[2] for e in kept) / max(small, 1),
            "fp_per_tile": fp / len(rows),
            "f1": 2 * tp / max(total + len(kept), 1),
        }
    return out


def select(curves):
    base = curves["full"][0.3]
    options = [
        (m, t, r)
        for m, c in curves.items()
        for t, r in c.items()
        if r["fp_per_tile"] <= base["fp_per_tile"]
        and r["small_recall"] >= base["small_recall"] - 0.02
    ]
    return max(options, key=lambda item: (item[2]["f1"], -item[2]["fp_per_tile"]))
