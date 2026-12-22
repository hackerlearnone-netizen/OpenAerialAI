"""Versioned inputs, resumable transfer and bounded CPU preparation."""

import hashlib
import io
import json
import time
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import requests
import torch
from hl.checkpoint import check
from hl.data import load, write
from PIL import Image, ImageDraw
from sensors02.training import atomic

from openaerialai.tracks.prepare import digest

PARTS = ("train", "validation", "test")
LABELS = {
    "songdo": ["car", "bus", "truck", "motorcycle"],
    "hit": ["person", "car", "bicycle", "othervehicle"],
    "parking": ["person", "car"],
}
LABELS["songdo-context"] = LABELS["songdo"]
RECORDS = {"songdo": 21728430, "hit": 7633134, "parking": 21216709}
PARKING = (
    "40m-random-walking.zip",
    "60m-random-walking.zip",
    "60m-crowd-moving-forward.zip",
)
HIT = "suojiashun/HIT-UAV-Infrared-Thermal-Dataset-v1.2.1.zip"
CHECKSUMS = {
    "train.zip": "521fff93d9a2d0034d1133188cde8fb6",
    "test.zip": "4a84cebf5accd465e08e01bee6a3524e",
    HIT: "bb6c5a33659b7507eae83458729c6109",
    "PASCAL.zip": "e9cea6a2b4c32653bd4d6dc06cb53b39",
    PARKING[0]: "54d2d9de7013add76e160ec165bdbab1",
    PARKING[1]: "af6668283dc1cc4bf69bf7568d716a31",
    PARKING[2]: "78a9c23e431e4a34f35d3e673d45c3e3",
}


def fetch(cache, task, name, deadline, *, record=None, expected=None):
    record = record or RECORDS[task]
    key = Path(name).name
    dest = cache / key
    receipt = cache / (key + ".json")
    if (
        dest.exists()
        and receipt.exists()
        and load(receipt)["record"] == record
        and load(receipt)["md5"] == (expected or CHECKSUMS[name])
        and digest(dest) == load(receipt)["sha256"]
    ):
        return dest
    expected = expected or CHECKSUMS[name]
    partial = dest.with_suffix(".part")
    urls = [
        f"https://zenodo.org/records/{record}/files/{name}?download=1",
        f"https://zenodo.org/api/records/{record}/files/{name}/content",
    ]
    for attempt in range(5):
        check(deadline)
        size = partial.stat().st_size if partial.exists() else 0
        try:
            with requests.get(
                urls[attempt % 2],
                headers={"Range": f"bytes={size}-"} if size else {},
                timeout=(20, 120),
                stream=True,
            ) as response:
                if response.status_code == 416:
                    partial.unlink(missing_ok=True)
                    continue
                response.raise_for_status()
                append = response.status_code == 206
                if append and not response.headers.get("Content-Range", "").startswith(
                    f"bytes {size}-"
                ):
                    raise ValueError("Invalid range")
                with partial.open("ab" if append else "wb") as f:
                    for block in response.iter_content(4 * 1024**2):
                        check(deadline)
                        f.write(block)
            with partial.open("rb") as f:
                actual = hashlib.file_digest(
                    f, lambda: hashlib.md5(usedforsecurity=False)
                ).hexdigest()
            if actual != expected:
                partial.unlink()
                continue
            partial.replace(dest)
            write(
                receipt,
                {
                    "record": record,
                    "name": name,
                    "md5": expected,
                    "sha256": digest(dest),
                },
            )
            return dest
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))
    raise ValueError("Download checksum mismatch " + key)


def hit(z, part):
    suffix = (
        "normal_json/annotations/" + ("val" if part == "validation" else part) + ".json"
    )
    meta = json.loads(z.read(next(k for k in z.namelist() if k.endswith(suffix))))
    images = {
        Path(k).name: k
        for k in z.namelist()
        if "/normal_json/" in "/" + k and k.lower().endswith((".jpg", ".png"))
    }
    classes = {c["id"]: c["name"].lower().replace(" ", "") for c in meta["categories"]}
    boxes = defaultdict(list)
    for ann in meta["annotation"]:
        label = classes[ann["category_id"]]
        x, y, w, h = ann["bbox"][:4]
        boxes[ann["image_id"]].append(
            [
                0 if label == "dontcare" else LABELS["hit"].index(label) + 1,
                x,
                y,
                x + w,
                y + h,
            ]
        )
    for row in meta["images"]:
        name = Path(row.get("file_name") or row["filename"]).name
        yield images[name], boxes[row["id"]]


def songdo(z, part):
    labels = {
        Path(k).stem: k
        for k in z.namelist()
        if "/labels/" in "/" + k and k.endswith(".txt")
    }
    keys = sorted(
        k
        for k in z.namelist()
        if "/images/" in "/" + k and k.lower().endswith((".jpg", ".png", ".jpeg"))
    )
    if part != "test":
        cut = int(len(keys) * 0.85)
        keys = keys[:cut] if part == "train" else keys[cut:]
    for key in keys:
        name = labels.get(Path(key).stem)
        if name is None:
            continue
        boxes = []
        for line in z.read(name).decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            c, x, y, w, h = map(float, line.split())
            if c not in range(4):
                raise ValueError("Songdo label")
            boxes.append([int(c) + 1, x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        yield key, boxes


def parking(z, annotations, part, deadline):
    import re
    import tempfile

    archives = sorted(k for k in z.namelist() if k.lower().endswith("_d.zip"))
    if not archives:
        raise ValueError("Missing DJI archives")
    per_clip = (750, 160, 240)[PARTS.index(part)] // len(archives)
    for archive in archives:
        clip = f"{int(Path(archive).stem.split('_')[-2]):02d}D"
        with tempfile.TemporaryFile() as tmp:
            with z.open(archive) as src:
                while block := src.read(4 * 1024**2):
                    check(deadline)
                    tmp.write(block)
            with ZipFile(tmp) as frames:
                names = sorted(
                    k
                    for k in frames.namelist()
                    if k.lower().endswith((".png", ".jpg", ".jpeg"))
                    and "__MACOSX" not in k
                )
                if not names:
                    raise ValueError("Empty DJI clip " + clip)
                for idx in np.linspace(
                    0, len(names) - 1, min(len(names), per_clip), dtype=int
                ):
                    check(deadline)
                    path = names[idx]
                    number = int(re.findall(r"\d+", Path(path).stem)[-1])
                    xml = f"PASCAL/{clip}/frame_{number:06d}.xml"
                    root = ElementTree.fromstring(annotations.read(xml))
                    boxes = []
                    for obj in root.findall("object"):
                        label = obj.findtext("name").lower().strip()
                        label = "person" if label == "human" else label
                        boxes.append(
                            [
                                LABELS["parking"].index(label) + 1,
                                *[
                                    float(obj.findtext("bndbox/" + k))
                                    for k in ("xmin", "ymin", "xmax", "ymax")
                                ],
                            ]
                        )
                    with Image.open(io.BytesIO(frames.read(path))) as im:
                        if im.size != (
                            int(root.findtext("size/width")),
                            int(root.findtext("size/height")),
                        ):
                            raise ValueError("Image and annotation dimensions differ")
                        x, targets = convert(im, boxes, "parking")
                    yield (
                        x,
                        {
                            "id": clip + "/" + path,
                            "boxes": targets,
                            "pixel_sha": hashlib.sha256(x.tobytes()).hexdigest(),
                        },
                    )


def convert(im, boxes, task):
    w, h = im.size
    target = (640, 512) if task == "hit" else (960, 544)
    im = im.convert("L" if task == "hit" else "RGB")
    kept = []
    for label, l, t, r, b in boxes:
        if task == "songdo":
            l, r, t, b = l * w, r * w, t * h, b * h
        l, r = max(0, l), min(w, r)
        t, b = max(0, t), min(h, b)
        if r <= l or b <= t:
            continue
        if label == 0:
            ImageDraw.Draw(im).rectangle((l, t, r, b), fill=114)
            continue
        kept.append(
            [
                label,
                l * target[0] / w,
                t * target[1] / h,
                r * target[0] / w,
                b * target[1] / h,
            ]
        )
    x = np.asarray(im.resize(target, Image.Resampling.BILINEAR))
    return x.reshape(target[1], target[0], -1).transpose(2, 0, 1), kept


def stage(bank, cache, task, part, deadline):
    name = {
        "songdo": "test.zip" if part == "test" else "train.zip",
        "parking": PARKING[PARTS.index(part)],
        "hit": HIT,
    }[task]
    archive = fetch(cache, task, name, deadline)
    with ZipFile(archive) as z:
        if task == "parking":
            with ZipFile(fetch(cache, task, "PASCAL.zip", deadline)) as ann:
                pairs = list(parking(z, ann, part, deadline))
                if not pairs or not any(r["boxes"] for _, r in pairs):
                    raise ValueError("No parking targets")
                return (
                    torch.from_numpy(np.stack([x for x, _ in pairs])),
                    [r for _, r in pairs],
                    archive,
                )
        else:
            pairs = list((songdo if task == "songdo" else hit)(z, part))
        limit = {
            "songdo": [1500, 300, 500],
            "parking": [750, 160, 240],
            "hit": [3000] * 3,
        }[task][PARTS.index(part)]
        rng = np.random.default_rng(2026)
        indices = rng.choice(len(pairs), min(limit, len(pairs)), replace=False)
        rows = []
        for i, j in enumerate(sorted(indices)):
            check(deadline)
            path, boxes = pairs[j]
            with Image.open(io.BytesIO(z.read(path))) as im:
                x, targets = convert(im, boxes, task)
            if i == 0:
                images = np.empty((len(indices), *x.shape), dtype=np.uint8)
            images[i] = x
            rows.append(
                {
                    "id": path,
                    "boxes": targets,
                    "pixel_sha": hashlib.sha256(images[i].tobytes()).hexdigest(),
                }
            )
            if i % 100 == 0:
                print(task, part, i, len(indices), flush=True)
    if not rows or not any(r["boxes"] for r in rows):
        raise ValueError("No annotations for " + name)
    return torch.from_numpy(images), rows, archive


def prepare(bank, source, deadline, tasks=("songdo",)):
    bank.mkdir(parents=True, exist_ok=True)
    cache = bank / "downloads"
    cache.mkdir(exist_ok=True)
    assets = {}
    meta = bank / "code.json"
    if meta.exists() and load(meta)["source"] != source:
        raise ValueError("Different CPU code")
    write(meta, {"source": source})
    for task in tasks:
        if task == "worldcover":
            from .world import prepare_world

            assets.update(prepare_world(bank, deadline))
            continue
        seen = set()
        for part in PARTS:
            check(deadline)
            stem = task + "-" + part
            meta = bank / (stem + ".json")
            tensor = bank / (stem + ".safetensors")
            if (
                not meta.exists()
                or not tensor.exists()
                or load(meta)["sha"] != digest(tensor)
                or load(meta)["source"] != source
            ):
                images, rows, archive = stage(bank, cache, task, part, deadline)
                keep = [i for i, row in enumerate(rows) if row["pixel_sha"] not in seen]
                if not keep:
                    raise ValueError("No unique frames")
                if len(keep) != len(rows):
                    images = images[keep]
                    rows = [rows[i] for i in keep]
                atomic({"x": images}, tensor)
                del images
                write(meta, {"rows": rows, "sha": digest(tensor), "source": source})
                if (
                    task == "parking"
                    or (task == "songdo" and part != "train")
                    or part == "test"
                ):
                    archive.unlink(missing_ok=True)
            info = load(meta)
            hashes = {row["pixel_sha"] for row in info["rows"]}
            if hashes & seen:
                raise ValueError("Overlapping images")
            seen.update(hashes)
            assets[meta.name] = digest(meta)
            assets[tensor.name] = info["sha"]
    write(
        bank / "ready.json",
        {
            "source": source,
            "tasks": list(tasks),
            "assets": assets,
            "receipts": [load(p) for p in sorted(cache.glob("*.json"))],
            "initialization": "random",
            "private": True,
        },
    )
    print("CPU complete. Save the private output.", flush=True)
