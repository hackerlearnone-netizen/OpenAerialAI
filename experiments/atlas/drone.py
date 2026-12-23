"""Maps05. Keep the original frame, then optionally add overlapping views."""

import torch
from hl.checkpoint import check
from hl.data import load, write
from maps.evaluation import coco, original
from maps04.runner import fit
from maps23.data import overlay
from maps23.runner import snapshot
from safetensors.torch import load_file
from torch.nn import functional as F
from torchvision.ops import batched_nms, box_iou

from openaerialai.tracks.prepare import digest


def views(net, image):
    h, w = image.shape[-2:]
    boxes, scores, labels = [], [], []
    base = net([image])[0]
    yield base
    for key, dst in zip(
        ("boxes", "scores", "labels"), (boxes, scores, labels), strict=True
    ):
        dst.append(base[key])
    for top in (0, 2 * h // 5):
        for left in (0, 2 * w // 5):
            tile = image[:, top : top + h - 2 * h // 5, left : left + w - 2 * w // 5]
            d = net([tile])[0]
            boxes.append(d["boxes"] + image.new_tensor([left, top, left, top]))
            scores.append(d["scores"])
            labels.append(d["labels"])
    b, s, c = map(torch.cat, (boxes, scores, labels))
    keep = batched_nms(b, s, c, 0.5)[:100]
    yield {"boxes": b[keep], "scores": s[keep], "labels": c[keep]}


def row_result(d, row, i):
    _, gt, shape = row
    predictions = []
    targets = torch.tensor(gt, dtype=torch.float).reshape(-1, 5)
    matches = 0
    fp = 0
    for b, k, s in zip(
        d["boxes"].tolist(), d["labels"].tolist(), d["scores"].tolist(), strict=True
    ):
        a, t, r, u = original(b, shape)
        if a >= r or t >= u:
            continue
        predictions.append(
            {"image_id": i, "category_id": k, "score": s, "bbox": [a, t, r - a, u - t]}
        )
        if s >= 0.5:
            overlap = box_iou(torch.tensor([b]), targets[:, 1:])[0]
            overlap[targets[:, 0] != k] = 0
            if len(overlap) and overlap.max() >= 0.5:
                targets[overlap.argmax(), 0] = -1
                matches += 1
            else:
                fp += 1
    return {"predictions": predictions, "tp": matches, "fp": fp}


def detail(x, factor):
    if factor == 1:
        return x
    return F.interpolate(
        F.avg_pool2d(x.float(), factor),
        size=x.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).to(x.dtype)


@torch.no_grad()
def assess(net, pair, folder, end, tiles, factor=1):
    x, rows = pair
    net.eval()
    folder.mkdir(parents=True, exist_ok=True)
    names = ["full", "combined"] if tiles else ["full"]
    summaries = {name: [] for name in names}
    for start in range(0, len(x), 16):
        file = folder / f"{start}.json"
        if not file.exists():
            chunk = {name: [] for name in names}
            for i in range(start, min(start + 16, len(x))):
                check(end)
                image = detail(x[i : i + 1], factor)[0].float() / 255
                for name, d in zip(names, views(net, image)):
                    chunk[name].append(row_result(d, rows[i], i))
            write(file, chunk)
        values = load(file)
        for name in names:
            summaries[name].extend(values[name])
    results = {}
    for name, items in summaries.items():
        check(end)
        if len(items) != len(rows):
            raise ValueError("Missing frames")
        result = coco(rows, [p for item in items for p in item["predictions"]])
        results[name] = {
            **result,
            "tp": [r["tp"] for r in items],
            "false_positives": sum(r["fp"] for r in items),
        }
    return results


def audit(a, b):
    losses = sum(u > v for u, v in zip(a["tp"], b["tp"], strict=True))
    regressions = [
        k
        for k, v in a["per_class"].items()
        if v is not None and (b["per_class"][k] is None or b["per_class"][k] < v)
    ]
    return {
        "frames_with_fewer_matches": losses,
        "class_regressions": regressions,
        "review": bool(
            losses
            or regressions
            or b["false_positives"] > a["false_positives"]
            or b["mAP"] < a["mAP"]
            or b["AP50"] < a["AP50"]
        ),
    }


def drone(net, data, labels, folder, auto, root, ready, end):
    best = folder / "best.safetensors"
    meta = folder / "fit.json"
    prior = {}
    for part in ("validation", "test"):
        prior[part] = assess(net, data[part], folder / ("control-" + part), end, False)[
            "full"
        ]
    prior["half"] = assess(net, data["test"], folder / "control-half", end, False, 2)[
        "full"
    ]
    if not meta.exists():
        overlay(root / "maps23-v1/data", ready, data["train"], end)
        x, _ = data["train"]
        # Only degrade a subset of the training crops. Leave the full frames intact.
        for b in x[::6].split(16):
            check(end)
            b.copy_(
                F.interpolate(
                    F.avg_pool2d(b.float(), 2),
                    size=b.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            )
        info = fit(net, data, labels, "drone", folder, auto, end, ready["extra"])
        write(meta, {**info, "sha": snapshot(net, best)})
    report = load(meta)
    if digest(best) != report["sha"]:
        raise ValueError("Changed detector")
    net.load_state_dict(load_file(str(best)))
    (folder / "resume.pt").unlink(missing_ok=True)
    panels = {}
    for part in ("validation", "test"):
        scores = {
            "control": prior[part],
            **assess(net, data[part], folder / part, end, True),
        }
        audits = {key: audit(prior[part], v) for key, v in scores.items()}
        if part == "validation":
            chosen = max(
                (k for k, v in audits.items() if not v["review"]),
                key=lambda k: scores[k]["mAP"],
            )
            write(folder / "policy.json", {"chosen": chosen})
        panels[part] = {"scores": scores, "audit": audits}
    half = {
        "control": prior["half"],
        **assess(net, data["test"], folder / "half", end, True, 2),
    }
    panels["half"] = {
        "scores": half,
        "audit": {k: audit(prior["half"], v) for k, v in half.items()},
    }
    return {"fit": report, "chosen": chosen, "panels": panels, "labels": labels}
