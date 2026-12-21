"""Thermal bounding boxes in original pixels. AP at IoU 0.50."""

import torch
from hl.checkpoint import check
from hl.data import load, write
from sensors.data import PARTS

from openaerialai.tracks.prepare import digest, read

LABELS = ["Person", "Car", "Bicycle", "OtherVehicle"]


def data(bank, tasks):
    result = {}
    for part in PARTS:
        path = bank / (part + ".json")
        if digest(path) != tasks[part]["boxes"]:
            raise ValueError("Invalid thermal boxes")
        result[part] = (read(bank, part, tasks[part]["images"])[0], load(path))
    return result


def loss(net, images, rows, ids, device):
    net.train()
    targets = []
    for i in ids.tolist():
        a = torch.tensor(rows[i][1], device=device, dtype=torch.float32).reshape(-1, 5)
        targets.append(dict(boxes=a[:, 1:], labels=a[:, 0].long()))
    return sum(net(images[ids.cpu()].to(device).float().expand(-1, 3, -1, -1) / 255, targets).values())


def ap50(rows, preds):
    import numpy as np

    scores = {}
    for cls, label in enumerate(LABELS, 1):
        gt = [np.array([b[1:] for b in boxes if b[0] == cls]).reshape(-1, 4) for _, boxes in rows]
        count = sum(map(len, gt))
        if count == 0:
            scores[label] = None
            continue
        hits = set()
        truth = []
        for i, c, score, x1, y1, x2, y2 in sorted(
            (p for p in preds if p[1] == cls), key=lambda p: -p[2]
        ):
            b = gt[i]
            if not len(b):
                truth.append(False)
                continue
            inter = np.maximum(0, np.minimum(b[:, 2:], [x2, y2]) - np.maximum(b[:, :2], [x1, y1])).prod(
                1
            )
            iou = inter / np.maximum(1e-9, (b[:, 2:] - b[:, :2]).prod(1) + (x2 - x1) * (y2 - y1) - inter)
            for j in np.argsort(-iou):
                if iou[j] >= 0.5 and (i, j) not in hits:
                    hits.add((i, j))
                    truth.append(True)
                    break
            else:
                truth.append(False)
        tp = np.cumsum(truth)
        precision = tp / np.arange(1, len(tp) + 1)
        scores[label] = float(
            np.mean(
                [
                    precision[tp >= threshold * count].max(initial=0)
                    for threshold in np.linspace(0, 1, 101)
                ]
            )
        )
    return dict(AP50=float(np.mean([v for v in scores.values() if v is not None])), per_class=scores)


@torch.no_grad()
def evaluate(net, split, deadline, device, folder=None):
    net.eval()
    images, rows = split
    preds = []
    for i in range(0, len(rows), 2):
        check(deadline)
        for j, r in enumerate(net(images[i : i + 2].to(device).float().expand(-1, 3, -1, -1) / 255)):
            preds.extend(
                [i + j, c, s, *box]
                for c, s, box in zip(r["labels"].tolist(), r["scores"].tolist(), r["boxes"].tolist())
            )
    if folder:
        write(
            folder / "detections.json", dict(filenames=[r[0] for r in rows], labels=LABELS, rows=preds)
        )
    return ap50(rows, preds)
