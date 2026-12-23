"""Recreate Vision3 fusion inputs with original source digests."""

import hashlib
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import torch
from hl.checkpoint import Pause, check
from hl.data import load, write
from safetensors.torch import save_file

from openaerialai.tracks.prepare import digest

PRIVATE = {
    "gated.safetensors": "92ba9165031f942f95099f3312546c1cc27aa2529b69a78508cc4cb58b0dc3ae",
    "optical.safetensors": "6e80cbccb08ce519eec1527f0f741307568356adf06276c33185ad92a392fa87",
    "sar.safetensors": "3506698eddcffb696fdd2a47b508e4593d73a00dc5da51535e20f5032e5f6e51",
    "sources.json": "a217c8db528c8bc30c6beb8d0b9c405d7093dea7888f370849127b1ab35610e4",
}
FLOOD = "https://storage.googleapis.com/sen1floods11/v1.1/"
SPLITS = {
    "train": "57be4dc440bf8a526effa77e06d4b8cb7a8484589c0bffa201d8e0f49e994beb",
    "valid": "04999b82b93e393c32a54ac85b2bf8a18b671f7a6f43a9478b340e8a9b9647fb",
    "test": "8b598c9438042f3ed8aed4484268387fae1aa5b660882e1c5b4c1218eba63d67",
}


def download(cache, url, deadline, expected=None):
    key = hashlib.sha256(url.encode()).hexdigest()
    path = cache / key
    meta = cache / (key + ".json")
    if (
        meta.exists()
        and path.exists()
        and digest(path) == (expected or load(meta)["sha"])
    ):
        return path
    for attempt in range(4):
        check(deadline)
        try:
            tmp = path.with_suffix(".tmp")
            with requests.get(url, timeout=60, stream=True) as r:
                r.raise_for_status()
                if not r.url.startswith("https://"):
                    raise ValueError("Unexpected redirect")
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        check(deadline)
                        if f.tell() + len(chunk) > (
                            6 * 1024**3 if expected else 128 * 1024**2
                        ):
                            raise ValueError("Oversized asset")
                        f.write(chunk)
            sha = digest(tmp)
            if expected and sha != expected:
                raise ValueError("Source changed " + url)
            tmp.replace(path)
            write(meta, {"url": url, "sha": sha})
            return path
        except Pause:
            raise
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def convert(cache, pairs, deadline, receipts):
    import rasterio
    from rasterio.warp import Resampling, reproject

    paths = []

    def fetch(line):
        name = line.split(",")[0]
        for group in ("LabelHand", "S1Hand", "S2Hand"):
            url = (
                FLOOD
                + f"data/flood_events/HandLabeled/{group}/"
                + name.replace("S1Hand", group)
            )
            download(cache, url, deadline, receipts[url])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, pairs))
    rows = []
    x = np.empty((len(pairs), 6, 512, 512), np.float16)
    y = np.empty((len(pairs), 512, 512), np.uint8)
    for i, line in enumerate(pairs):
        if i % 20 == 0:
            print("Paired scenes", i, len(pairs), flush=True)
        s1, label = line.strip().split(",")
        if label != s1.replace("S1Hand", "LabelHand"):
            raise ValueError("Unpaired flood scene")

        def source(group, s1=s1):
            check(deadline)
            name = s1.replace("S1Hand", group)
            url = FLOOD + f"data/flood_events/HandLabeled/{group}/{name}"
            p = download(cache, url, deadline, receipts[url])
            paths.append(p)
            return rasterio.open(p)

        with source("LabelHand") as truth:
            if truth.shape != (512, 512) or not truth.crs:
                raise ValueError("Missing reference grid")
            mask = truth.read(1)
            valid = np.isin(mask, [0, 1])
            for group, bands, start in [
                ("S1Hand", [1, 2], 0),
                ("S2Hand", [4, 3, 2, 8], 2),
            ]:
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
        rows.append({"name": s1, "valid": int(valid.sum())})
    return {"x": torch.from_numpy(x), "y": torch.from_numpy(y)}, rows, paths


def unpack(bank):
    if not all(
        (bank / k).exists() and digest(bank / k) == h for k, h in PRIVATE.items()
    ):
        with zipfile.ZipFile(bank / "fusion-private.zip") as z:
            for k, h in PRIVATE.items():
                if z.getinfo(k).file_size > 3_000_000:
                    raise ValueError("Unexpected private input")
                blob = z.read(k)
                if hashlib.sha256(blob).hexdigest() != h:
                    raise ValueError("Bad private input " + k)
                (bank / k).write_bytes(blob)
    return load(bank / "sources.json")


def floods(bank, local, deadline, receipts):
    cache = local / "sen1"
    cache.mkdir(parents=True, exist_ok=True)
    seen = set()
    out = {}
    for part, key, count in (
        ("train", "train", 252),
        ("validation", "valid", 89),
        ("test", "test", 90),
    ):
        manifest = download(
            cache,
            FLOOD + f"splits/flood_handlabeled/flood_{key}_data.csv",
            deadline,
            SPLITS[key],
        )
        lines = manifest.read_text().strip().splitlines()
        if len(lines) != count or len(set(lines) - seen) != count:
            raise ValueError("Changed Sen1Floods11 split")
        seen.update(lines)
        out[part] = []
        for start in range(0, len(lines), 12):
            check(deadline)
            batch = lines[start : start + 12]
            dst = bank / f"fusion-{part}-{start}.safetensors"
            meta = dst.with_suffix(".json")
            if not (
                meta.exists()
                and dst.exists()
                and load(meta)["lines"] == batch
                and digest(dst) == load(meta)["sha"]
            ):
                data, rows, _ = convert(cache, batch, deadline, receipts)
                tmp = dst.with_suffix(".tmp")
                save_file(data, str(tmp))
                tmp.replace(dst)
                write(meta, {"sha": digest(dst), "lines": batch, "rows": rows})
            out[part].append([dst.name, load(meta)["sha"]])
            print("Fusion", part, start + len(batch), "/", count, flush=True)
    return out
