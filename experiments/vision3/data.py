"""CPU-only, split-resumable preparation of native tiles and paired images."""

import io
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import torch
from hl.checkpoint import check
from hl.data import load, write
from maps.data import SOURCE, WEIGHTS
from PIL import Image, ImageDraw
from sensors02.training import atomic
from sensors1417.data import FLOOD, SPLITS, download

from openaerialai.tracks.prepare import digest

PARTS = ("train", "validation", "test")
LEVIR = "https://huggingface.co/datasets/EVER-Z/torchange_levircd/resolve/0e2b4b4f7fd844f33ae7924ce81f3da4ae6d2e3e/data/"
SHARDS = {
    "train": [
        "45a90a04992c93e846ce05b590e14b62058a0a72bec590bc89388a2cc16abfd4",
        "db9f789a12007f1e44cd7c169c9d9612b0682a09e9c803c84dfc0ec59ca7ba42",
        "49165a3098a7bfffde214d2fe22fd024bf265c76829a12c6a89907a970b5f7d8",
        "dca3f46f21baca3dd3c6848cf9d04d90e61315438fbf71dd178c7d88012dccb3",
    ],
    "validation": ["93b55d2067e3dc25f9e133669d4094e41c7a9d4f4e6dc266d09579857aa17d1a"],
    "test": ["76ac39913ff20e2215b1d187599c95efa70d89175818b5b35041e1a9691e5f51"],
}


def native(im, text, rng, train):
    im = im.convert("RGB")
    boxes = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        a, b, w, h, valid, c = map(int, line.split(",")[:6])
        if min(w, h) <= 0:
            continue
        if not valid or c in (0, 11):
            ImageDraw.Draw(im).rectangle((a, b, a + w, b + h), fill=(114, 114, 114))
        elif 1 <= c <= 10:
            boxes.append((c, a, b, a + w, b + h))
        else:
            raise ValueError("Unexpected class")
    small = [r for r in boxes if (r[3] - r[1]) * (r[4] - r[2]) < 1024]
    origin = [int(rng.integers(max(1, n - 511))) for n in im.size]
    if train and small and rng.random() < 0.75:
        _, a, b, x, y = small[rng.integers(len(small))]
        origin = [
            int(np.clip(t - rng.integers(64, 448), 0, max(n - 512, 0)))
            for n, t in zip(im.size, [(a + x) // 2, (b + y) // 2])
        ]
    u, v = origin
    tile = im.crop((u, v, u + 512, v + 512))
    keep = []
    for c, a, b, x, y in boxes:
        l, t, r, d = max(a - u, 0), max(b - v, 0), min(x - u, 512), min(y - v, 512)
        if r > l and d > t:
            keep.append([c, l, t, r, d])
    return np.asarray(tile).transpose(2, 0, 1), dict(origin=origin, boxes=keep)


def drone(cache, part, deadline):
    url, sha = SOURCE[part]
    path = download(cache, url, deadline, sha)
    rng = np.random.default_rng(180)
    rows = []
    with ZipFile(path) as z:
        names = sorted(
            p for p in z.namelist() if p.endswith(".jpg") and PurePosixPath(p).parent.name == "images"
        )
        count = {"train": 1800, "validation": 400, "test": 800}[part]
        if len(names) < count:
            raise ValueError("Missing drone images")
        data = np.empty((count, 3, 512, 512), np.uint8)
        for i, p in enumerate(rng.choice(names, count, replace=False)):
            check(deadline)
            q = PurePosixPath(str(p))
            txt = z.read(str(q.parent.parent / "annotations" / (q.stem + ".txt"))).decode("utf-8-sig")
            with Image.open(io.BytesIO(z.read(str(p)))) as im:
                data[i], row = native(im, txt, rng, part == "train")
            rows.append(dict(name=q.stem, **row))
    return dict(x=torch.from_numpy(data)), rows, [path]


def change_labels(mask):
    # The pinned LEVIR-CD PNGs include sparse positive values 156 and 254.
    if not np.isin(mask, [0, 1, 156, 254, 255]).all():
        raise ValueError("Unexpected change labels")
    return mask > 0


def change(cache, part, deadline):
    import pyarrow.parquet as pq

    files = []
    rows = []
    n = {"train": 445, "validation": 64, "test": 128}[part]
    x = np.empty((n, 6, 512, 512), np.uint8)
    y = np.empty((n, 512, 512), np.uint8)
    for i, sha in enumerate(SHARDS[part]):
        key = "val" if part == "validation" else part
        url = LEVIR + f"{key}-{i:05d}-of-{len(SHARDS[part]):05d}.parquet"
        path = download(cache, url, deadline, sha)
        files.append(path)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
            for row in batch.to_pylist():
                check(deadline)
                idx = len(rows)
                for j, k in enumerate(("t1_image", "t2_image", "change_mask")):
                    with Image.open(io.BytesIO(row[k]["bytes"])) as im:
                        if im.size != (1024, 1024):
                            raise ValueError("Unexpected LEVIR shape")
                        if j == 2:
                            mask = np.asarray(im.resize((512, 512), Image.Resampling.NEAREST))
                            if mask.ndim == 3:
                                mask = mask[:, :, 0]
                            y[idx] = change_labels(mask)
                        else:
                            x[idx, j * 3 : j * 3 + 3] = np.asarray(
                                im.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
                            ).transpose(2, 0, 1)
                rows.append(dict(name=row["image_name"]))
    if len(rows) != n:
        raise ValueError("Unexpected scene count")
    return dict(x=torch.from_numpy(x), y=torch.from_numpy(y)), rows, files


def fusion(cache, part, deadline):
    import rasterio
    from rasterio.warp import Resampling, reproject

    key = "valid" if part == "validation" else part
    manifest = download(
        cache, FLOOD + f"splits/flood_handlabeled/flood_{key}_data.csv", deadline, SPLITS[key]
    )
    paths = [manifest]
    pairs = manifest.read_text().strip().splitlines()
    rows = []
    x = np.empty((len(pairs), 6, 512, 512), np.float16)
    y = np.empty((len(pairs), 512, 512), np.uint8)
    for i, line in enumerate(pairs):
        if i % 20 == 0:
            print("Paired scenes", i, len(pairs), flush=True)
        s1, label = line.strip().split(",")
        if label != s1.replace("S1Hand", "LabelHand"):
            raise ValueError("Unpaired flood scene")

        def source(group):
            check(deadline)
            name = s1.replace("S1Hand", group)
            p = download(cache, FLOOD + f"data/flood_events/HandLabeled/{group}/{name}", deadline)
            paths.append(p)
            return rasterio.open(p)

        with source("LabelHand") as truth:
            if truth.shape != (512, 512) or not truth.crs:
                raise ValueError("Missing reference grid")
            mask = truth.read(1)
            valid = np.isin(mask, [0, 1])
            for group, bands, start in [("S1Hand", [1, 2], 0), ("S2Hand", [4, 3, 2, 8], 2)]:
                with source(group) as src:
                    if not src.crs or src.count < max(bands):
                        raise ValueError("Incomplete input " + s1)
                    out = np.full((len(bands), 512, 512), np.nan, np.float32)
                    for j, b in enumerate(bands):
                        reproject(
                            rasterio.band(src, b),
                            out[j],
                            dst_transform=truth.transform,
                            dst_crs=truth.crs,
                            dst_nodata=np.nan,
                            resampling=Resampling.bilinear,
                        )
                    valid &= np.isfinite(out).all(0)
                    if start == 0:
                        valid &= out.min(0) > -100
                        out = (np.clip(out, -35, 5) + 35) / 40
                    else:
                        valid &= out.max(0) > 0
                        out = np.clip(out / 10000.0, 0, 1)
                    x[i, start : start + len(bands)] = np.nan_to_num(out)
            y[i] = np.where(valid, mask, 255)
        rows.append(dict(name=s1, valid=int(valid.sum())))
    return dict(x=torch.from_numpy(x), y=torch.from_numpy(y)), rows, paths


def prepare(bank, source, deadline):
    cache = bank / "downloads"
    cache.mkdir(exist_ok=True)
    assets = {}
    name, sha = WEIGHTS["det"]
    if not (bank / name).exists() or digest(bank / name) != sha:
        path = download(cache, "https://download.pytorch.org/models/" + name, deadline, sha)
        path.replace(bank / name)
    assets[name] = sha
    for task, fn in [("drone", drone), ("change", change), ("fusion", fusion)]:
        seen = set()
        for part in PARTS:
            check(deadline)
            stem = f"{task}-{part}"
            print("Checking", stem, flush=True)
            tensor = bank / (stem + ".safetensors")
            meta = bank / (stem + ".json")
            if not meta.exists():
                data, rows, files = fn(cache, part, deadline)
                if "y" in data and not (data["y"] == 1).any():
                    raise ValueError("No positives in " + stem)
                atomic(data, tensor)
                del data
                write(meta, dict(rows=rows, sha=digest(tensor)))
                for path in files:
                    path.unlink(missing_ok=True)
            info = load(meta)
            if digest(tensor) != info["sha"]:
                raise ValueError("Damaged " + stem)
            for row in info["rows"]:
                if row["name"] in seen:
                    raise ValueError("Repeated scene " + row["name"])
                seen.add(row["name"])
            assets[tensor.name] = info["sha"]
            assets[meta.name] = digest(meta)
    manifest = bank / "ready.json"
    receipts = load(manifest)["receipts"] if manifest.exists() else {}
    records = sorted(cache.glob("*.json"))
    receipts.update({r["url"]: r["sha"] for r in map(load, records)})
    write(bank / "ready.json", dict(source=source, assets=assets, receipts=receipts))
    for record in records:
        record.unlink()
    print("Ready. Save the entire private CPU output.", flush=True)
