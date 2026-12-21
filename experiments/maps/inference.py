"""Load private Maps checkpoints and apply them to unannotated RGB images."""

import torch
from hl.data import load
from PIL import Image, ImageOps
from safetensors.torch import load_file

from openaerialai.tracks.common import restore
from openaerialai.tracks.prepare import digest

from .data import OBJECTS, SIDE, letterbox, pixels
from .evaluation import original
from .models import build


def restored(root, run_id, task, device="cpu"):
    if task not in ("land", "drone"):
        raise ValueError("Expected an RGB checkpoint")
    bank = root / "maps-v1"
    folder = bank / "runs" / run_id / task
    path = folder / "best.safetensors"
    if digest(path) != load(folder / "fit.json")["sha"]:
        raise ValueError("Modified fit")
    model = build(task, bank / "data")
    restore(model, load_file(str(path)))
    return model.to(device).eval()


@torch.no_grad()
def predict_image(model, image, threshold=0.35):
    image = ImageOps.exif_transpose(image).convert("RGB")
    device = next(model.parameters()).device
    if hasattr(model, "roi_heads"):
        x, _, shape = letterbox(image, "")
        output = model(x[None].to(device).float() / 255)[0]
        boxes = []
        for coords, label, score in zip(
            output["boxes"].tolist(), output["labels"].tolist(), output["scores"].tolist()
        ):
            if score < threshold:
                continue
            x1, y1, x2, y2 = original(coords, shape)
            if x1 < x2 and y1 < y2:
                boxes.append(dict(label=OBJECTS[label - 1], score=score, xyxy=[x1, y1, x2, y2]))
        return boxes
    x = pixels(image.resize((SIDE, SIDE), Image.Resampling.BILINEAR))
    mask = model(x[None].to(device))[0].argmax(0).byte().cpu().numpy()
    return Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST)
