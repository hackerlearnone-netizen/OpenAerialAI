"""Pinned CPU preparation for independent sensor pilots."""

import json
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from hl.checkpoint import check
from hl.data import load, write
from openaerialai.adaptation.cache import _fetch
from openaerialai.tracks.prepare import _save, digest

HF = "https://huggingface.co/datasets/"
SOURCES = {
    "sar": (
        HF + "wangyi111/EuroSAT-SAR/resolve/0c8997d72b71af1ff162e33ab0bce265d9430083/EuroSAT-SAR.zip",
        922267666,
        "3ffad1e8bb3c2b0c2941ed60b978d78f43a77c9b3bddd6fe35c34ab655459c10",
    ),
    "thermal": (
        HF
        + "huseyincavus/nighteye-hit-uav/resolve/63f2fc6d12c55ff2544a8d31f58b79f541c30895/HIT-UAV-Infrared-Thermal-Dataset-v1.2.1.zip",
        814751578,
        "5fed15d2ff895afb16c0ca328ea19353f416d7543e6f39ba54e44ca26c538555",
    ),
    "temporal": (
        "https://www.timeseriesclassification.com/aeon-toolkit/Crop.zip",
        6093811,
        "6755bf248661ebfe9c3dba59f757d660f7d8ac97e7174c19543573cbe68909bd",
    ),
}
PARTS = ("train", "validation", "test")


def group_split(x, y, parts):
    # Identical decoded inputs always stay together, even with conflicting labels.
    buckets = [[] for _ in parts]
    for i, row in enumerate(x):
        slot = int.from_bytes(sha256(row.tobytes()).digest()[:8], "big") % 10
        buckets[int(slot == 9) if len(parts) == 2 else max(0, slot - 7)].append(i)
    return {k: (x[ids], y[ids]) for k, ids in zip(parts, buckets)}


def sar(z, deadline):
    from rasterio import MemoryFile

    files = sorted(n for n in z.namelist() if n.endswith(".tif"))
    labels = sorted({n.split("/")[-2] for n in files})
    if len(files) != 27000 or len(labels) != 10:
        raise ValueError("Unexpected EuroSAT-SAR layout")
    x = np.empty((len(files), 2, 64, 64), dtype=np.float32)
    y = np.empty(len(files), dtype=np.int64)
    for i, n in enumerate(files):
        if i % 1000 == 0:
            check(deadline)
            print("SAR", i, len(files), flush=True)
        with MemoryFile(z.read(n)) as mem, mem.open() as ds:
            if (ds.count, ds.height, ds.width) != (2, 64, 64):
                raise ValueError(n)
            x[i] = ds.read()
        y[i] = labels.index(n.split("/")[-2])
    return labels, group_split(x, y, PARTS)


def thermal(z, deadline):
    base = next(
        n.split("annotations/")[0]
        for n in z.namelist()
        if n.endswith("/normal_json/annotations/train.json")
    )
    labels = ["Person", "Car", "Bicycle", "OtherVehicle"]
    data = {}
    seen = set()
    for key, part, count in [
        ("test", "test", 579),
        ("validation", "val", 290),
        ("train", "train", 2029),
    ]:
        doc = json.loads(z.read(base + "annotations/" + part + ".json"))
        if len(doc["images"]) != count or [c["name"] for c in doc["categories"]] != labels + [
            "DontCare"
        ]:
            raise ValueError("Unexpected HIT-UAV schema")
        targets = {r["id"]: np.zeros(4, np.float32) for r in doc["images"]}
        for a in doc["annotation"]:
            if a["category_id"] != 4:
                targets[a["image_id"]][a["category_id"]] = 1
        xs, ys = [], []
        for r in doc["images"]:
            check(deadline)
            with Image.open(BytesIO(z.read(base + part + "/" + r["filename"]))) as im:
                x = np.asarray(im.convert("L").resize((320, 256), Image.Resampling.BILINEAR))
            h = sha256(x.tobytes()).digest()
            if h not in seen:
                xs.append(x)
                ys.append(targets[r["id"]])
                seen.add(h)
        data[key] = np.stack(xs)[:, None], np.stack(ys)
    return labels, data


def temporal(z, deadline):
    check(deadline)
    data = {}
    for name, count in [("TRAIN", 7200), ("TEST", 16800)]:
        a = np.loadtxt(z.open("Crop_" + name + ".txt"), dtype=np.float32)
        if a.shape != (count, 47):
            raise ValueError("Unexpected Crop shape")
        x, y = a[:, None, 1:], a[:, 0].astype(np.int64) - 1
        if name == "TRAIN":
            data.update(group_split(x, y, PARTS[:2]))
        else:
            data["test"] = x, y
    return [str(i) for i in range(1, 25)], data


READERS = {"sar": sar, "thermal": thermal, "temporal": temporal}


def prepare(bank, local, deadline, source):
    local.mkdir(parents=True, exist_ok=True)
    manifest = {"source": source, "tasks": {}}
    for task, (url, size, checksum) in SOURCES.items():
        check(deadline)
        folder = bank / task
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / "index.json"
        if meta.exists():
            prev = load(meta)
            if prev["source"] == source and all(
                (folder / (k + ".safetensors")).exists()
                and digest(folder / (k + ".safetensors")) == prev["files"][k]
                for k in PARTS
            ):
                manifest["tasks"][task] = prev
                print("Reusing", task, flush=True)
                continue
        path = local / (task + ".zip")
        print("Preparing", task, flush=True)
        if not path.exists():
            _fetch(url, path, size, checksum, deadline)
        if digest(path) != checksum:
            raise ValueError("Damaged archive " + task)
        with ZipFile(path) as z:
            labels, data = READERS[task](z, deadline)
        info = dict(source=source, archive=checksum, labels=labels, files={}, counts={})
        for k in PARTS:
            x, y = data[k]
            if not len(x) or not np.isfinite(x).all():
                raise ValueError(f"Invalid {task} {k}")
            if task == "thermal":
                if not ((y.sum(0) > 0) & (y.sum(0) < len(y))).all():
                    raise ValueError("Missing thermal labels")
            elif set(y) != set(range(len(labels))):
                raise ValueError(f"Missing class in {task} {k}")
            info["files"][k] = _save(folder, k, torch.from_numpy(x), torch.from_numpy(y))
            info["counts"][k] = len(y)
        write(meta, info)
        manifest["tasks"][task] = info
        print(task, info["counts"], flush=True)
        del data, x, y
    write(bank / "ready.json", manifest)
    print("Ready for Sensors", flush=True)
