"""Pinned acquisitions and disjoint development/test inputs."""

import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import torch
from hl.checkpoint import check
from hl.data import write
from PIL import Image
from sensors.data import PARTS, SOURCES

from openaerialai.adaptation.cache import _fetch
from openaerialai.tracks.prepare import _save, digest

HS = "https://raw.githubusercontent.com/gokriznastic/HybridSN/8e9fd37cdcbff5f9717433cddb83f5215f9ec54e/data/"
LAS = "https://raw.githubusercontent.com/r-lidar/lidR/f40d4688ec926588e58f21db55d081525174159c/inst/extdata/"
PAN = "https://huggingface.co/datasets/XavierJiezou/pansharpening-datasets/resolve/de64fdad7fa8aa4606ad50795d628fa1cd6b5d0c/PanBench.zip"
FILES = {
    "PaviaU.mat": (HS, "28447fa87f7a5797845e9a189c0da85e23b1d06a4ba7361e5ff44efbf834d2fb"),
    "PaviaU_gt.mat": (HS, "23f6a426928f9b32984adffe659e29f554f9fb6c93b5a107528d308d5087a829"),
    "Megaplot.laz": (LAS, "e6526a427e3a7554dc7fd9df13900b8365b2136c6ff219a9fc130844c853a627"),
    "MixedConifer.laz": (LAS, "b7af31a4cf752044e493c3620d4f4301aa41553dd840502569f2f110ad876eb3"),
}
RANGES = {
    "WV3": (4595121448, 4959285237, "7ffe648b566fba4d5f3ee5b03fa98b2a1090490d045b36cc984184aeaed66ae0"),
    "WV4": (5050274121, 5410276317, "48b0baf096a1d084a847ed8f4ab7b9db7ddca686149a08c479ec797ea8d31c87"),
}


def get(work, name, deadline):
    url, sha = FILES[name]
    path = work / name
    if not path.exists():
        _fetch(url + name, path, 40000000, sha, deadline)
    if digest(path) != sha:
        raise ValueError(name)
    return path


def hyper(work, deadline):
    from scipy.io import loadmat

    cube = loadmat(get(work, "PaviaU.mat", deadline))["paviaU"]
    gt = loadmat(get(work, "PaviaU_gt.mat", deadline))["paviaU_gt"]
    labels = [
        "Asphalt",
        "Meadows",
        "Gravel",
        "Trees",
        "Painted metal sheets",
        "Bare soil",
        "Bitumen",
        "Self-blocking bricks",
        "Shadows",
    ]
    i, j = np.nonzero(gt)
    blocks = (i // 12) * 100 + j // 12
    split = np.random.default_rng(42).integers(10, size=blocks.max() + 1)[blocks]
    data = {}
    for k, ids in zip(PARTS, (split < 7, split == 7, split >= 8)):
        data[k] = cube[i[ids], j[ids]].astype("float32"), gt[i[ids], j[ids]].astype("int64") - 1
    return labels, data


def lidar(work, deadline):
    import laspy
    from scipy.spatial import cKDTree

    data = {}
    for name in ("Megaplot.laz", "MixedConifer.laz"):
        cloud = laspy.read(get(work, name, deadline))
        xyz = cloud.xyz
        for key in ("train", "validation") if name == "Megaplot.laz" else ("test",):
            ids = np.ones(len(xyz), dtype=bool)
            if key != "test":
                cutoff = np.quantile(xyz[:, 0], 0.8)
                ids = xyz[:, 0] < cutoff if key == "train" else xyz[:, 0] >= cutoff
            coords = xyz[ids]
            neighbors = cKDTree(coords[:, :2]).query(coords[:, :2], k=32)[1]
            offsets = coords[neighbors] - coords[:, None, :]
            data[key] = (
                offsets.transpose(0, 2, 1).astype("float32"),
                (np.asarray(cloud.classification)[ids] == 2).astype("int64"),
            )
    return ["other", "ground"], data


def pan_bytes(work, key, deadline):
    import requests

    start, end, sha = RANGES[key]
    p = work / key
    if not p.exists():
        with requests.get(
            PAN, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=300, stream=True
        ) as r:
            if (
                r.status_code != 206
                or r.headers.get("Content-Range") != f"bytes {start}-{end - 1}/5487175006"
            ):
                raise ValueError("PanBench server did not return requested range")
            with p.open("wb") as f:
                for chunk in r.iter_content(2**20):
                    check(deadline)
                    f.write(chunk)
    if digest(p) != sha:
        raise ValueError("PanBench payload mismatch")
    return p


def pan(work, deadline):
    import struct
    import zlib

    labels = ["water", "urban", "vegetation"]
    rows = {k: [] for k in PARTS}
    seen = set()
    for key in RANGES:
        with pan_bytes(work, key, deadline).open("rb") as f:
            while (h := f.read(30))[:4] == b"PK\x03\x04" and len(h) == 30:
                _, _, flags, codec, _, _, crc, size, raw, ns, ex = struct.unpack("<I5H3I2H", h)
                name = f.read(ns).decode()
                extra = f.read(ex)
                if size == 0xFFFFFFFF:
                    raw, size = struct.unpack_from("<QQ", extra, 4)
                if not name.startswith(key + "/PAN_1024/"):
                    break
                b = f.read(size)
                label = name.rsplit("_", 1)[-1].split(".")[0]
                if label not in labels:
                    continue
                if codec == 8:
                    b = zlib.decompress(b, -15)
                if len(b) != raw or zlib.crc32(b) != crc:
                    raise ValueError(name)
                with Image.open(io.BytesIO(b)) as im:
                    if im.size != (1024, 1024) or len(im.getbands()) != 1:
                        raise ValueError(name)
                    x = np.asarray(im.convert("F").resize((224, 224), Image.Resampling.BILINEAR))
                code = hashlib.sha256(x.tobytes()).digest()
                if code in seen:
                    continue
                seen.add(code)
                part = "test" if key == "WV4" else "validation" if code[0] < 51 else "train"
                rows[part].append((x, labels.index(label)))
    return labels, {
        k: (np.stack([x for x, _ in v])[:, None], np.array([y for _, y in v], dtype=np.int64))
        for k, v in rows.items()
    }


def prepare03(bank, work, deadline):
    tasks = {}
    for task, reader in (("hyper", hyper), ("lidar", lidar), ("pan", pan)):
        print("Preparing", task, flush=True)
        folder = bank / task
        folder.mkdir(parents=True, exist_ok=True)
        labels, data = reader(work, deadline)
        info = dict(labels=labels, files={}, counts={})
        for part, (x, y) in data.items():
            print(task, part, x.shape, np.bincount(y), flush=True)
            if set(y) != set(range(len(labels))) or not np.isfinite(x).all():
                raise ValueError("Missing classes or invalid features")
            info["counts"][part] = len(y)
            info["files"][part] = _save(folder, part, torch.from_numpy(x), torch.from_numpy(y))
        tasks[task] = info
    return tasks


def prepare04(bank, work, deadline):
    from shutil import copyfile

    from maps.data import WEIGHTS
    from sensors02 import MOCO, URL

    bank.mkdir(parents=True, exist_ok=True)
    det, det_sha = WEIGHTS["det"]
    for name, url, size, sha in [
        (det, "https://download.pytorch.org/models/" + det, 167502836, det_sha),
        ("moco.pth", URL, 94349125, MOCO),
        ("thermal.zip", *SOURCES["thermal"]),
    ]:
        print("Checking", name, flush=True)
        path = work / name
        if not path.exists():
            _fetch(url, path, size, sha, deadline)
        if digest(path) != sha:
            raise ValueError(name)
        if name != "thermal.zip":
            copyfile(path, bank / name)
    tasks = {}
    with ZipFile(work / "thermal.zip") as z:
        base = next(
            n.split("annotations/")[0]
            for n in z.namelist()
            if n.endswith("/normal_json/annotations/train.json")
        )
        for k, part in zip(PARTS, ("train", "val", "test")):
            doc = json.loads(z.read(base + "annotations/" + part + ".json"))
            rows = {im["id"]: [] for im in doc["images"]}
            for ann in doc["annotation"]:
                c = ann["category_id"]
                x, y, w, h = ann["bbox"]
                if c < 4 and w > 0 and h > 0:
                    rows[ann["image_id"]].append([c + 1, x, y, x + w, y + h])
            images = np.empty((len(rows), 1, 512, 640), np.uint8)
            boxes = []
            for i, r in enumerate(doc["images"]):
                check(deadline)
                with Image.open(io.BytesIO(z.read(base + part + "/" + r["filename"]))) as im:
                    images[i, 0] = np.asarray(im.convert("L"))
                boxes.append([r["filename"], rows[r["id"]]])
            write(bank / (k + ".json"), boxes)
            tasks[k] = dict(
                images=_save(bank, k, torch.from_numpy(images), torch.arange(len(rows))),
                boxes=digest(bank / (k + ".json")),
                count=len(rows),
            )
            print(k, len(rows), sum(len(b[1]) for b in boxes), flush=True)
            del images
    return tasks
