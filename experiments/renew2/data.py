"""Versioned commercial-use source pilots. Never stage historical weights."""

import csv
import io
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from hl.checkpoint import check
from hl.data import load, write
from PIL import Image
from renew.data import PARTS, fetch
from sensors02.training import atomic

from openaerialai.tracks.prepare import digest

SOURCES = {
    "urban": (
        10814413,
        {
            "MU_42.zip": "42692aae4dad98ec1187aa58d321e3b1",
            "MU_42_masks.zip": "332596248e980ae039c6a95f99c55dc2",
            "MU_43.zip": "23a4e0f8dbd403fe031f0f8393f86230",
            "MU_43_masks.zip": "fe3c8c8c72b3ba1349d18ba87f0e0336",
            "MU_16.zip": "09e5379cb5f9d39864b92c95b05f8ee0",
            "MU_16_masks.zip": "d9ca3b02fefa805651f3f4242b577fe8",
            "MU_01.zip": "aec526982db5e1e224c50f34a9bd22c1",
            "MU_01_masks.zip": "78717ad310b0b53c4e2b7e7b7c63e0e3",
            "MU_15.zip": "d74d09d3bb527630fdd02b525087e0ad",
            "MU_15_masks.zip": "efd7acd2e831545f0c9a2033c83d26eb",
            "MU_02.zip": "ac1f569f5b3073636550d043ad138f9c",
            "MU_02_masks.zip": "54aaacf45b1943f750c56b119196869d",
            "KA_02.zip": "cdf6e2ceac1588d061dfaded3c7ece50",
            "KA_02_masks.zip": "f875fb66263b41980b605d4ffa540352",
        },
    ),
    "ships": (18391027, {"UEIKAP_SAR.zip": "356148359a9ae6b7ae3d3cec2fb61304"}),
    "air": (7426506, {"20181029_D1_0900_0930.zip": "5baa30412a4814b65dd34ae4e297f861"}),
    "sim": (19207203, {"images.zip": "1ca6e14fbbb93eaa41c9fc7ccc8d774a"}),
}


def source(cache, key, name, deadline):
    record, checks = SOURCES[key]
    return fetch(cache, key, name, deadline, record=record, expected=checks[name])


def write_split(bank, key, part, tensors, rows):
    stem = bank / f"{key}-{part}"
    if not rows or any(len(x) != len(rows) for x in tensors.values()):
        raise ValueError("Empty or mismatched " + stem.name)
    atomic(
        {k: v.contiguous() for k, v in tensors.items()},
        stem.with_suffix(".safetensors"),
    )
    write(
        stem.with_suffix(".json"),
        {"rows": rows, "sha": digest(stem.with_suffix(".safetensors"))},
    )
    print(stem.name, len(rows), flush=True)


FRAME_COUNTS = {
    "MU_01": 79,
    "MU_15": 66,
    "MU_42": 59,
    "MU_02": 75,
    "MU_43": 49,
    "KA_02": 38,
    "MU_16": 86,
}


def urban(bank, cache, deadline):
    for part, flights in zip(
        PARTS,
        [("MU_01", "MU_15", "MU_42"), ("MU_02", "MU_43"), ("KA_02", "MU_16")],
        strict=True,
    ):
        xs = []
        ys = []
        rows = []
        for flight in flights:
            path = source(cache, "urban", flight + ".zip", deadline)
            masks = source(cache, "urban", flight + "_masks.zip", deadline)
            with ZipFile(path) as z, ZipFile(masks) as m:
                names = sorted(
                    n
                    for n in z.namelist()
                    if n.endswith(".npy") and n.startswith("images/")
                )
                if len(names) != FRAME_COUNTS[flight]:
                    raise ValueError("Unexpected frame count for " + flight)
                for name in names:
                    check(deadline)
                    x = np.load(io.BytesIO(z.read(name)), allow_pickle=False)
                    y = np.load(
                        io.BytesIO(m.read(name.replace("images/", "masks/", 1))),
                        allow_pickle=False,
                    )
                    if (
                        x.shape != (3000, 3750, 4)
                        or x.dtype != np.uint8
                        or y.shape != x.shape[:2]
                        or y.min() < 0
                        or y.max() > 9
                    ):
                        raise ValueError("Unexpected TUFSeg arrays " + name)
                    # Six fixed native-scale windows. Window choices never inspect labels.
                    for top in (550, 1950):
                        for left in (250, 1600, 2900):
                            xs.append(
                                x[top : top + 512, left : left + 512]
                                .transpose(2, 0, 1)
                                .copy()
                            )
                            ys.append(
                                y[top : top + 512, left : left + 512].astype(np.uint8)
                            )
                            rows.append({"frame": name, "xy": [left, top]})
        write_split(
            bank,
            "urban",
            part,
            {"x": torch.from_numpy(np.stack(xs)), "y": torch.from_numpy(np.stack(ys))},
            rows,
        )


def hulls(text, w, h):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        c, *points = map(float, line.split())
        if c not in (0, 1) or len(points) < 6 or not np.isfinite(points).all():
            raise ValueError("Unexpected polygon")
        if c == 1:
            continue
        xy = np.clip(np.array(points).reshape(-1, 2), 0, 1) * [w, h]
        l, t = xy.min(0)
        r, b = xy.max(0)
        if r > l and b > t:
            boxes.append([1, float(l), float(t), float(r), float(b)])
    return boxes


def ships(bank, cache, deadline):
    with ZipFile(source(cache, "ships", "UEIKAP_SAR.zip", deadline)) as z:
        names = [n for n in z.namelist() if "/images/" in n and n.endswith(".png")]
        groups = defaultdict(list)
        for n in sorted(names):
            groups[re.search(r"\d{8}T\d{6}", n)[0]].append(n)
        if len(groups) < 6:
            raise ValueError("Too few acquisitions")
        keys = np.random.default_rng(37).permutation(sorted(groups))
        for part, sub in zip(
            PARTS,
            np.split(keys, [int(0.6 * len(keys)), int(0.8 * len(keys))]),
            strict=True,
        ):
            xs = []
            rows = []
            for group in sub:
                for name in groups[group]:
                    check(deadline)
                    label = name.replace("/images/", "/labels/")[:-4] + ".txt"
                    if label not in z.namelist():
                        raise ValueError("Missing SAR annotation " + label)
                    boxes = hulls(z.read(label).decode("utf-8-sig"), 512, 512)
                    with Image.open(io.BytesIO(z.read(name))) as im:
                        xs.append(
                            np.asarray(im.convert("RGB").resize((512, 512))).transpose(
                                2, 0, 1
                            )
                        )
                    rows.append({"acquisition": str(group), "boxes": boxes})
            if not any(r["boxes"] for r in rows):
                raise ValueError("Missing hull labels")
            write_split(
                bank, "ships", part, {"x": torch.from_numpy(np.stack(xs))}, rows
            )


def crop(image):
    return np.asarray(image.convert("RGB").resize((64, 64))).transpose(2, 0, 1)


def air(bank, cache, deadline):
    with ZipFile(source(cache, "air", "20181029_D1_0900_0930.zip", deadline)) as z:
        names = sorted(
            k for k in z.namelist() if "/Frames/" in k and k.endswith(".jpg")
        )
        if len(names) != 2000:
            raise ValueError("Unexpected pNEUMA frames")
        seen = set()
        for part, start, count in zip(
            PARTS, [0, 1050, 1700], [300, 120, 160], strict=True
        ):
            xs = []
            rows = []
            current = set()
            for i, name in enumerate(names[start : start + count]):
                check(deadline)
                meta = name.replace("/Frames/", "/Annotations/")[:-4] + ".csv"
                annotations = csv.DictReader(
                    io.StringIO(z.read(meta).decode("utf-8-sig"))
                )
                with Image.open(io.BytesIO(z.read(name))) as image:
                    for item in annotations:
                        ident = int(item["ID"])
                        if ident in seen:
                            continue
                        x, y = [
                            round(float(item[k])) for k in ("x_img [px]", "y_img [px]")
                        ]
                        if not (0 <= x < image.width and 0 <= y < image.height):
                            continue
                        xs.append(crop(image.crop((x - 48, y - 48, x + 48, y + 48))))
                        rows.append({"id": ident, "frame": i, "xy": [x, y]})
                        current.add(ident)
            seen.update(current)
            write_split(bank, "air", part, {"x": torch.from_numpy(np.stack(xs))}, rows)


def sim(bank, cache, deadline):
    with ZipFile(source(cache, "sim", "images.zip", deadline)) as z:
        names = sorted(k for k in z.namelist() if k.endswith(".jpg"))
        train_ids = sorted(
            {int(Path(n).stem.split("_")[0]) for n in names if "/train/" in n}
        )
        val_ids = set(np.random.default_rng(42).choice(train_ids, 75, replace=False))
        for part in PARTS:
            xs = []
            rows = []
            for name in names:
                person, camera, frame = Path(name).stem.split("_")
                ident = int(person)
                split = (
                    ("validation" if ident in val_ids else "train")
                    if "/train/" in name
                    else "test"
                )
                if split != part:
                    continue
                if part == "test" and ident in train_ids:
                    raise ValueError("Overlapping SimVeRi IDs")
                check(deadline)
                with Image.open(io.BytesIO(z.read(name))) as im:
                    xs.append(crop(im))
                rows.append(
                    {
                        "id": ident,
                        "camera": camera,
                        "frame": int(frame),
                        "query": "/query/" in name,
                    }
                )
            write_split(bank, "sim", part, {"x": torch.from_numpy(np.stack(xs))}, rows)


def prepare(bank, source, deadline, tasks=("urban", "ships")):
    cache = bank / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    assets = {}
    for task in tasks:
        marker = bank / (task + ".done.json")
        if not marker.exists():
            {"urban": urban, "ships": ships, "air": air, "sim": sim}[task](
                bank, cache, deadline
            )
            files = {
                f"{task}-{part}.{ext}": digest(bank / f"{task}-{part}.{ext}")
                for part in PARTS
                for ext in ("json", "safetensors")
            }
            write(marker, {"source": source, "files": files})
        state = load(marker)
        if state["source"] != source or any(
            digest(bank / name) != sha for name, sha in state["files"].items()
        ):
            raise ValueError("Changed inputs " + task)
        assets.update(state["files"])
        for key in SOURCES[task][1]:
            (cache / key).unlink(missing_ok=True)
    write(
        bank / "ready.json",
        {
            "source": source,
            "assets": assets,
            "tasks": list(tasks),
            "private": True,
            "initialization": "random",
            "receipts": [load(p) for p in sorted(cache.glob("*.json"))],
        },
    )
    print("Ready. Keep private.", flush=True)
