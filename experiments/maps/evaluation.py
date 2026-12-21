"""Dense and detection evaluation on previously unseen examples."""

import contextlib
import io
from time import monotonic

import torch
from hl.checkpoint import check
from hl.data import write
from hl.seg import confusion, metrics
from PIL import Image, ImageDraw

from .data import OBJECTS


def original(box, shape):
    w, h, nw, nh, left, top = shape
    return [
        max(0, min(w, (v - left) * w / nw)) if i % 2 == 0 else max(0, min(h, (v - top) * h / nh))
        for i, v in enumerate(box)
    ]


def coco(rows, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = COCO()
    anns = []
    images = []
    for i, (key, boxes, shape) in enumerate(rows):
        images.append(dict(id=i, width=shape[0], height=shape[1], file_name=key + ".jpg"))
        for cls, *box in boxes:
            a, b, c, d = original(box, shape)
            anns.append(
                dict(
                    id=len(anns) + 1,
                    image_id=i,
                    category_id=cls,
                    bbox=[a, b, c - a, d - b],
                    area=(c - a) * (d - b),
                    iscrowd=0,
                )
            )
    truth.dataset = dict(
        images=images,
        annotations=anns,
        categories=[dict(id=i + 1, name=k) for i, k in enumerate(OBJECTS)],
    )
    if not anns:
        raise ValueError("Missing ground truth")
    if not predictions:
        return dict(
            mAP=0.0,
            AP50=0.0,
            AP75=0.0,
            recall100=0.0,
            per_class={
                k: 0.0 if any(a["category_id"] == i + 1 for a in anns) else None
                for i, k in enumerate(OBJECTS)
            },
        )
    with contextlib.redirect_stdout(io.StringIO()):
        truth.createIndex()
        evaluation = COCOeval(truth, truth.loadRes([dict(p) for p in predictions]), "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    stats = evaluation.stats.tolist()

    def ap(values):
        valid = values[values >= 0]
        return float(valid.mean()) if valid.size else None

    return dict(
        mAP=stats[0],
        AP50=stats[1],
        AP75=stats[2],
        recall100=stats[8],
        per_class={k: ap(evaluation.eval["precision"][:, :, i, 0, -1]) for i, k in enumerate(OBJECTS)},
    )


@torch.no_grad()
def detect(model, data, deadline, folder=None):
    model.eval()
    images, rows = data
    predictions = []
    examples = 0
    start = monotonic()
    for offset in range(0, len(images), 2):
        check(deadline)
        outputs = model(images[offset : offset + 2].float() / 255)
        for j, out in enumerate(outputs):
            i = offset + j
            key, _, shape = rows[i]
            preview = None
            if folder and examples < 5 and any(label == 6 for label, *_ in rows[i][1]):
                preview = Image.fromarray(images[i].permute(1, 2, 0).cpu().numpy())
                draw = ImageDraw.Draw(preview)
                examples += 1
            for box, cls, score in zip(
                out["boxes"].tolist(), out["labels"].tolist(), out["scores"].tolist()
            ):
                a, b, c, d = original(box, shape)
                if a >= c or b >= d:
                    continue
                predictions.append(
                    dict(image_id=i, category_id=cls, score=score, bbox=[a, b, c - a, d - b])
                )
                if preview and score >= 0.35:
                    draw.rectangle(box, outline="yellow" if cls == 6 else "cyan", width=2)
                    draw.text(
                        box[:2],
                        f"{OBJECTS[cls - 1]} {score:.2f}",
                        fill="white",
                        stroke_width=1,
                        stroke_fill="black",
                    )
            if preview:
                preview.save(folder / f"example_{i}.jpg")
    elapsed = monotonic() - start
    check(deadline)
    result = coco(rows, predictions)
    if folder:
        write(
            folder / "detections.json",
            dict(filenames=[r[0] + ".jpg" for r in rows], classes=OBJECTS, predictions=predictions),
        )
    return dict(result, images=len(rows), inference_and_export_prep_s=elapsed)


@torch.no_grad()
def segment(model, data, labels, deadline, folder=None):
    model.eval()
    images, y = data
    cm = torch.zeros(len(labels), len(labels), dtype=torch.long, device=y.device)
    for offset in range(0, len(images), 8):
        check(deadline)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
            p = model(images[offset : offset + 8]).argmax(1)
        cm += confusion(p, y[offset : offset + 8], len(labels))
        if offset == 0 and folder:
            for i, mask in enumerate(p[:5]):
                im = Image.fromarray(mask.byte().cpu().numpy())
                im.save(folder / f"mask_{i}.png")
                im.putpalette([30, 38, 46, 246, 105, 85, 34, 177, 91, 64, 147, 249, 249, 210, 61])
                im.save(folder / f"preview_{i}.png")
    return dict(metrics(cm, labels), images=len(images))
