"""CPU-only preparation. Preserve Sensors04 inputs and stage a self-contained bank."""

from pathlib import Path
import shutil
import io
from zipfile import ZipFile
from hashlib import sha256

import numpy as np
import torch
from PIL import Image
from hl.checkpoint import check
from hl.data import fetch, load, write
from maps.data import WEIGHTS
from sensors.data import PARTS, SOURCES, temporal
from sensors02 import MOCO
from sensors34 import SEEDS
from openaerialai.tracks.prepare import digest, _save
from openaerialai.environment_spatial_data import read_spatial_manifests
from openaerialai.environment_spatial_plan import SPLITS, SPLIT_SOURCE

HF = "https://huggingface.co/"
CHRONOS = HF + "amazon/chronos-t5-tiny/resolve/66d386d445a0bec4ac959388767900d8157f72f7/"
REMOTE = {
    "model.safetensors": (
        CHRONOS + "model.safetensors",
        "eed458758bd8165d80f496a90bcd2cfed9f1bf7d7b08677acd64e0f7d72bdcf2",
    ),
    "config.json": (
        CHRONOS + "config.json",
        "b107d9011b8cf4557d2cae9d2ab5be07af8ff102d2d4ff19b452f44c3af76552",
    ),
    "flir.parquet": (
        HF
        + "datasets/Francesco/flir-camera-objects/resolve/84d6a2506ce7524e3315d8e399e21642b187101d/data/test-00000-of-00001-135a7244612639cc.parquet",
        "c8371356007cf740a079ea1e0390d5f4f686789e79a3d6d4be4551324d275066",
    ),
    "breizh.npz": (
        HF
        + "datasets/sokhymera/breizhcrops/resolve/499dcbac64d7b96f6db89ae6804952f363b835d1/breizhcrops_l2a_grid15_min4_CLD0_median.npz",
        "ce51be797eb0230376406c7af9fae6eec993922e22aca178f60b5649cef159ec",
    ),
}
name, sha = WEIGHTS["seg"]
REMOTE[name] = ("https://download.pytorch.org/models/" + name, sha)


def clean(parts):
    # Training takes priority. Remove repeated exact sequences, including within each fold.
    seen = set()
    result = {}
    for key in PARTS:
        x, y = parts[key]
        keep = []
        for i, row in enumerate(x):
            h = sha256(row.tobytes()).digest()
            if h not in seen:
                keep.append(i)
                seen.add(h)
        result[key] = x[keep], y[keep]
    return result


def spatial(work, deadline):
    import rasterio

    folder = work / "splits"
    for name, md5, _ in SPLITS.values():
        fetch(SPLIT_SOURCE + name, folder / name, md5, deadline)
    regions, _ = read_spatial_manifests(folder, deadline)
    url, _, sha = SOURCES["sar"]
    path = work / "sar.zip"
    fetch(url, path, sha, deadline)
    with ZipFile(path) as z:
        files = {Path(n).stem + ".jpg": n for n in z.namelist() if n.endswith(".tif")}
        if set(files) != set().union(*regions.values()):
            raise ValueError("Mismatched spatial IDs")
        labels = sorted({n.split("/")[1] for n in files.values()})
        parts = {}
        for part, region in zip(PARTS, ("train", "val", "test")):
            ids = sorted(regions[region])
            x = np.empty((len(ids), 2, 64, 64), np.float32)
            y = np.empty(len(ids), np.int64)
            for i, key in enumerate(ids):
                if i % 1000 == 0:
                    check(deadline)
                    print("Spatial", part, i, flush=True)
                with rasterio.MemoryFile(z.read(files[key])) as mem, mem.open() as ds:
                    x[i] = ds.read()
                y[i] = labels.index(files[key].split("/")[1])
            parts[part] = x, y
    return labels, clean(parts)


def crop(work, deadline):
    url, _, sha = SOURCES["temporal"]
    path = work / "crop.zip"
    fetch(url, path, sha, deadline)
    with ZipFile(path) as z:
        labels, parts = temporal(z, deadline)
    return labels, clean(parts)


def flir(work, bank, deadline):
    import pyarrow.parquet as pq

    path = work / "flir.parquet"
    fetch(REMOTE[path.name][0], path, REMOTE[path.name][1], deadline)
    archive = pq.ParquetFile(path)
    rows = []
    images = np.empty((archive.metadata.num_rows, 1, 512, 640), dtype=np.uint8)
    mapping = {4: 1, 2: 2, 1: 3}
    for batch in archive.iter_batches(batch_size=32):
        check(deadline)
        for r in batch.to_pylist():
            with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                w, h = im.size
                if (w, h) != (r["width"], r["height"]):
                    raise ValueError("Inconsistent FLIR dimensions")
                images[len(rows), 0] = np.asarray(
                    im.convert("L").resize((640, 512), Image.Resampling.BILINEAR)
                )
            boxes = []
            obj = r["objects"]
            for c, (a, b, u, v) in zip(obj["category"], obj["bbox"], strict=True):
                if c in mapping and u > 0 and v > 0:
                    boxes.append(
                        [mapping[c], a * 640 / w, b * 512 / h, (a + u) * 640 / w, (b + v) * 512 / h]
                    )
            rows.append([str(r["image_id"]), boxes])
    if {box[0] for _, boxes in rows for box in boxes} != {1, 2, 3}:
        raise ValueError("FLIR classes changed")
    write(bank / "flir.json", rows)
    return dict(
        images=_save(bank, "flir", torch.from_numpy(images), torch.arange(len(rows))),
        boxes=digest(bank / "flir.json"),
        count=len(rows),
    )


def stage(bank, prior, old, record):
    if load(prior / "ready.json") != record["cpu"] or load(old / "weights.json") != record["weights"]:
        raise ValueError("Attach original Sensors04 CPU and training outputs")

    def copy(path, name, sha):
        dst = bank / name
        if not dst.exists() or digest(dst) != sha:
            shutil.copyfile(path, dst)
        if digest(dst) != sha:
            raise ValueError("Modified Sensors04 file " + name)

    for seed in SEEDS:
        key = f"{seed}/detection/frcnn/best.safetensors"
        copy(old / key, f"parent-{seed}.safetensors", record["weights"][key])
    for part, meta in record["cpu"]["tasks"].items():
        for ext, key in [(".json", "boxes"), (".safetensors", "images")]:
            copy(prior / (part + ext), part + ext, meta[key])
    name, sha = WEIGHTS["det"]
    copy(prior / name, name, sha)
    copy(prior / "moco.pth", "moco.pth", MOCO)


SMALL = HF + "amazon/chronos-t5-small/resolve/9f3b5a35068afff053d560264a07c79f8f777a53/"
REMOTE.update(
    {
        "small-config.json": (
            SMALL + "config.json",
            "76b7445a93491851e434733a138b67e26eda4375f83e08f80a07383c6b3f571a",
        ),
        "small-model.safetensors": (
            SMALL + "model.safetensors",
            "9c8b6fde5300f72b01c173153bf9288fa0a200614275bf0585071ad71a6a3d43",
        ),
    }
)


def breizh(work, deadline):
    path = work / "breizh.npz"
    fetch(REMOTE[path.name][0], path, REMOTE[path.name][1], deadline)
    with np.load(path, allow_pickle=False) as z:
        names = z["feature_names"].tolist()
        ids = z["ids"]
        y = z["y"]
        if len(np.unique(ids)) != len(y):
            raise ValueError("Repeated parcel IDs")
        x = z["X"]

    def band(b):
        return x[:, [names.index(f"{b}_d{day}") for day in range(1, 362, 15)]]

    nir, red = band("B8"), band("B4")
    ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
    valid = np.isfinite(ndvi).all(1) & (np.abs(ndvi) <= 1.001).all(1)
    labels = [0, 1, 2, 3, 5, 7, 8]
    rng = np.random.default_rng(68)
    rows = {k: [] for k in PARTS}
    for j, label in enumerate(labels):
        check(deadline)
        idx = rng.permutation(np.flatnonzero(valid & (y == label)))[:1000]
        if len(idx) != 1000:
            raise ValueError("Insufficient valid parcels")
        for k, group in zip(PARTS, np.split(idx, [700, 850])):
            rows[k].extend((i, j) for i in group)
    parts = {}
    for k, group in rows.items():
        rng.shuffle(group)
        idx, target = zip(*group)
        values = torch.from_numpy(ndvi[list(idx), None, :])
        parts[k] = (
            torch.nn.functional.interpolate(values, 46, mode="linear", align_corners=True).numpy(),
            np.asarray(target, np.int64),
        )
    return list(map(str, labels)), clean(parts)


def prepare(bank, prior, old, record, work, source, deadline):
    from .models import encoder

    bank.mkdir(exist_ok=True, parents=True)
    stage(bank, prior, old, record)
    for name, (url, sha) in REMOTE.items():
        if name.endswith((".npz", ".parquet")):
            continue
        check(deadline)
        path = bank / name
        if not path.exists() or digest(path) != sha:
            fetch(url, path, sha, deadline)
    for kind in ("tiny", "small"):
        encoder(bank, kind)
    tasks = {}
    for task, reader in [("flir", flir), ("sar", spatial), ("crop", crop), ("breizh", breizh)]:
        print("CPU", task, flush=True)
        meta = bank / (task + "-index.json")
        if meta.exists() and load(meta)["source"] == source:
            info = load(meta)["info"]
            files = (
                {bank / "flir.json": info["boxes"], bank / "flir.safetensors": info["images"]}
                if task == "flir"
                else {bank / task / (k + ".safetensors"): v for k, v in info["files"].items()}
            )
            if all(f.exists() and digest(f) == sha for f, sha in files.items()):
                tasks[task] = info
                continue
        check(deadline)
        if task == "flir":
            info = flir(work, bank, deadline)
        else:
            folder = bank / task
            folder.mkdir(exist_ok=True)
            labels, parts = reader(work, deadline)
            info = dict(labels=labels, files={}, support={})
            for k, (x, y) in parts.items():
                if set(y) != set(range(len(labels))) or not np.isfinite(x).all():
                    raise ValueError("Missing class or invalid values " + task + " " + k)
                info["support"][k] = np.bincount(y).tolist()
                info["files"][k] = _save(folder, k, torch.from_numpy(x), torch.from_numpy(y))
            print(task, info["support"], flush=True)
            del parts, x, y
        write(meta, dict(source=source, info=info))
        tasks[task] = info
    write(bank / "ready.json", dict(source=source, tasks=tasks))
    print("Ready for Sensors06 through Sensors08. Save private output.", flush=True)
