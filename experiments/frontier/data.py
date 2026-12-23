"""Sensors28–35 data, with disjoint spatial or event splits."""

import io
from contextlib import ExitStack
from zipfile import ZipFile

import numpy as np
import torch
from hl.checkpoint import check
from hl.data import load, write
from renew.data import PARTS, fetch
from renew.world import CODES, TILES, paths
from renew2.data import urban
from sensors02.training import atomic

from openaerialai.tracks.prepare import digest

GROUPS = {
    28: "urban",
    29: "urban",
    30: "world",
    31: "world",
    32: "forest",
    33: "forest",
    34: "hyper",
    35: "change",
}
SOURCES = {
    "forest": (15591546, {"Bile_Labe_Valley.zip": "b6a589520ab54f1ca31763574465deac"}),
    "change": (
        16916355,
        {"LandsatNaturalDisasters.zip": "4684c34a0f9e2bf09ac16934bc59c95f"},
    ),
    "hyper": (
        21501098,
        {
            "HU_processed_hsi.mat": "42132207c6572f8c3c35ac15f6a7f406",
            "HU_processed_gt.mat": "ee57018f7e675d4c7eb436ccc0898be0",
            "PU_processed_gt.mat": "25ff50926180c409d132bb883327bd4e",
            "PU_processed_hsi.mat": "165a3c7488995f54a19add47c7eed4cd",
            "WDC_processed_gt.mat": "b7b6036af1c15dc62a0a71ba76753b44",
            "WDC_processed_hsi.mat": "73daff57d958e9f961edcbfdf983e6d1",
        },
    ),
}


def files(cache, group, deadline):
    record, manifest = SOURCES[group]
    return {
        k: fetch(cache, group, k, deadline, record=record, expected=v)
        for k, v in manifest.items()
    }


def save(bank, name, x, y, details):
    if (
        len(x) != len(y)
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError(name)
    dst = bank / (name + ".safetensors")
    atomic(
        {
            "x": torch.tensor(np.asarray(x), dtype=torch.float32),
            "y": torch.tensor(np.asarray(y)),
        },
        dst,
    )
    write(
        bank / (name + ".json"),
        {"shape": list(np.shape(x)), "source": details, "sha": digest(dst)},
    )
    print(name, np.shape(x), flush=True)


def world(bank, cache, deadline):
    import rasterio as rio
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    lut = np.full(256, 255, np.uint8)
    lut[CODES] = np.arange(11)
    for part, tiles in TILES.items():
        name = "world-" + part
        xs, ys, refs = [], [], []
        for lat, lon in tiles:
            rgb, gt = paths(lat, lon)
            sw = rgb.replace("rgbnir", "swir").replace("_S2RGBNIR", "_SWIR")
            sar = (
                rgb.replace("-s2.", "-s1.")
                .replace("rgbnir", "vvvhratio")
                .replace("_S2RGBNIR", "_S1VVVHratio")
            )
            with ExitStack() as stack:
                enter = stack.enter_context
                enter(
                    rio.Env(
                        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                        GDAL_HTTP_MAX_RETRY="4",
                    )
                )
                datasets = [enter(rio.open(u)) for u in [rgb, sw, sar, gt]]
                im = datasets[0]
                if [d.count for d in datasets] != [4, 2, 3, 1] or not all(
                    d.crs for d in datasets
                ):
                    raise ValueError("ESA bands")
                aligned = [
                    enter(
                        WarpedVRT(
                            d,
                            crs=im.crs,
                            transform=im.transform,
                            width=im.width,
                            height=im.height,
                            resampling=rio.enums.Resampling.nearest,
                        )
                    )
                    for d in datasets[1:]
                ]
                for i in (1536, 4096, 6656, 9216):
                    for j in (1536, 4096, 6656, 9216):
                        check(deadline)
                        w = Window(i, j, 256, 256)
                        a, b, c, y = [
                            d.read(window=w, masked=True) for d in [im, *aligned]
                        ]
                        bad = np.logical_or.reduce(
                            [np.ma.getmaskarray(z).any(0) for z in (a, b, c, y)]
                        )
                        label = lut[y.filled(0)[0]]
                        label[bad] = 255
                        if (label != 255).mean() < 0.8:
                            continue
                        xs.append(
                            np.concatenate(
                                [
                                    a.filled(0) / 10000.0,
                                    b.filled(0) / 254.0,
                                    c.filled(0) / 65535.0,
                                ]
                            ).clip(0, 1)
                        )
                        ys.append(label)
                        refs.append([rgb, sw, sar, gt, i, j])
                print("ESA", lat, lon, len(xs), flush=True)
        save(bank, name, xs, ys, refs)


def spectra(a):
    # A relative channel coordinate is a proxy, not a wavelength calibration.
    t = torch.tensor(a, dtype=torch.float32)
    t = torch.nn.functional.interpolate(
        t[:, None], size=64, mode="linear", align_corners=True
    )[:, 0]
    return (
        (t - t.mean(1, keepdim=True)) / t.std(1, keepdim=True).clamp_min(1e-6)
    ).numpy()


def hyper(bank, cache, deadline):
    from scipy.io import loadmat

    paths = files(cache, "hyper", deadline)

    def array(name):
        (a,) = [v for k, v in loadmat(paths[name]).items() if not k.startswith("_")]
        return a

    for part, key in zip(PARTS, ["HU", "PU", "WDC"], strict=True):
        x = array(key + "_processed_hsi.mat")
        y = array(key + "_processed_gt.mat")
        if x.shape[:2] != y.shape or set(np.unique(y)) != {0, 1, 2, 3, 4}:
            raise ValueError(key)
        save(bank, "hyper-" + part, spectra(x[y > 0]), y[y > 0] - 1, [key, x.shape[-1]])


def normalize_rgb(rgb):
    # This archive stores 8-bit RGB values in 16-bit bands. The alpha band uses 65535.
    if rgb.min() < 0 or rgb.max() > 255:
        raise ValueError("Unexpected orthophoto color range")
    return rgb / 255.0


def forest(bank, cache, deadline):
    import laspy
    import rasterio
    from scipy.spatial import cKDTree

    with ZipFile(next(iter(files(cache, "forest", deadline).values()))) as z:
        for part, site in zip(PARTS, ["MID", "HIGH", "LOW"], strict=True):
            names = [
                n
                for n in z.namelist()
                if n.startswith(site + "_") and "/plot_level/" in n
            ]

            def read(end, names=names):
                (name,) = [n for n in names if n.endswith(end)]
                return z.read(name)

            points = laspy.read(io.BytesIO(read("_ALS.las")))
            xyz = points.xyz
            with (
                rasterio.MemoryFile(read("_orthoimagery.tif")) as mem,
                mem.open() as ds,
            ):
                rows, cols = rasterio.transform.rowcol(
                    ds.transform, xyz[:, 0], xyz[:, 1]
                )
                rows, cols = np.array(rows), np.array(cols)
                if np.any(
                    (rows < 0) | (cols < 0) | (rows >= ds.height) | (cols >= ds.width)
                ):
                    raise ValueError("ALS and RGB extent mismatch")
                rgb = ds.read([1, 2, 3])[:, rows, cols].T.astype(float)
                rgb = normalize_rgb(rgb)
            # One-metre DSM and local relief from raw returns, without ground labels.
            cells = np.floor(xyz[:, :2]).astype(int)
            unique, ids = np.unique(cells, axis=0, return_inverse=True)
            ids = ids.reshape(-1)
            top = np.full(len(unique), -np.inf)
            np.maximum.at(top, ids, xyz[:, 2])
            bottom = np.full(len(unique), np.inf)
            np.minimum.at(bottom, ids, xyz[:, 2])
            dist, neighbors = cKDTree(xyz[:, :2]).query(xyz[:, :2], k=24)
            heights = xyz[neighbors, 2]
            geometry = np.stack(
                [
                    xyz[:, 2] - heights.min(1),
                    heights.max(1) - xyz[:, 2],
                    heights.std(1),
                    dist[:, -1],
                    top[ids] - xyz[:, 2],
                ],
                1,
            )
            valid = np.isin(points.classification, [1, 2])
            save(
                bank,
                "forest-" + part,
                np.column_stack([rgb, geometry])[valid],
                (points.classification[valid] == 2).astype(np.int64),
                site,
            )
            # Predict observed vertical span using RGB only, one example per cell.
            sums = np.stack([np.bincount(ids, weights=c) for c in rgb.T], axis=1)
            counts = np.bincount(ids)
            keep = counts >= 3
            mean = sums / counts[:, None]
            var = (
                np.stack([np.bincount(ids, weights=c * c) for c in rgb.T], axis=1)
                / counts[:, None]
                - mean**2
            )
            save(
                bank,
                "height-" + part,
                np.column_stack([mean, np.maximum(0, var) ** 0.5])[keep],
                (top - bottom)[keep].astype(np.float32),
                site,
            )
            atomic(
                {
                    "xy": torch.tensor(unique),
                    "dsm": torch.tensor(top),
                    "minimum_return": torch.tensor(bottom),
                },
                bank / ("dsm-" + part + ".safetensors"),
            )


def change(bank, cache, deadline):
    import rasterio

    with ZipFile(next(iter(files(cache, "change", deadline).values()))) as z:
        masks = sorted(
            n for n in z.namelist() if "/changesL8/" in n and n.endswith(".tif")
        )
        if len(masks) != 8:
            raise ValueError("Unexpected event count")
        for part in PARTS:
            xs, ys, refs = [], [], []
            for mask in masks:
                event = mask.split("/")[-3]
                subset = (
                    "validation"
                    if event in ("landslide_bigsur", "EMSR260_02VIADANA")
                    else "test"
                    if event in ("landslide_santalucia", "fire_camp")
                    else "train"
                )
                if subset != part:
                    continue
                check(deadline)
                names = sorted(
                    n
                    for n in z.namelist()
                    if f"/{event}/L8/" in n and n.endswith(".tif")
                )
                if len(names) != 5 or names[-1].split("/")[-1] != mask.split("/")[-1]:
                    raise ValueError(event)
                dates = [names[0], names[-2], names[-1]]
                with rasterio.MemoryFile(z.read(mask)) as m, m.open() as labels:
                    y = labels.read(1)
                images = []
                for date in dates:
                    with rasterio.MemoryFile(z.read(date)) as m, m.open() as ds:
                        if ds.shape != y.shape or ds.descriptions[:3] != (
                            "B2",
                            "B3",
                            "B4",
                        ):
                            raise ValueError(date)
                        images.append(ds.read([3, 2, 1]))
                x = np.concatenate(images)
                y[~np.isfinite(x).all(0) | (y > 1)] = 255
                h, w = y.shape
                pad = ((0, -h % 128), (0, -w % 128))
                x = np.pad(np.nan_to_num(x).clip(0, 1), ((0, 0), *pad))
                y = np.pad(y, pad, constant_values=255)
                for i in range(0, h, 128):
                    for j in range(0, w, 128):
                        target = y[i : i + 128, j : j + 128]
                        if (target == 255).all():
                            continue
                        xs.append(x[:, i : i + 128, j : j + 128])
                        ys.append(target)
                        refs.append([dates, i, j])
            save(bank, "change-" + part, xs, ys, refs)


def prepare(bank, source, deadline, tasks):
    cache = bank / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    assets = {}
    for group in dict.fromkeys(GROUPS[t] for t in tasks if t != 36):
        marker = bank / (group + ".done.json")
        if not marker.exists():
            print("Preparing", group, flush=True)
            {
                "world": world,
                "urban": urban,
                "forest": forest,
                "change": change,
                "hyper": hyper,
            }[group](bank, cache, deadline)
            keys = [group] + (["height"] if group == "forest" else [])
            names = [
                f"{k}-{part}.{ext}"
                for k in keys
                for part in PARTS
                for ext in ("json", "safetensors")
            ]
            if group == "forest":
                names.extend(f"dsm-{p}.safetensors" for p in PARTS)
            write(
                marker,
                {"source": source, "files": {k: digest(bank / k) for k in names}},
            )
        state = load(marker)
        if state["source"] != source or any(
            digest(bank / k) != sha for k, sha in state["files"].items()
        ):
            raise ValueError("Changed " + group)
        assets.update(state["files"])
        for archive in cache.glob("*.zip"):
            archive.unlink()
    write(
        bank / "ready.json",
        {
            "source": source,
            "tasks": tasks,
            "assets": assets,
            "receipts": [load(p) for p in sorted(cache.glob("*.json"))],
            "private": True,
        },
    )
    print("Ready. Keep private.", flush=True)
