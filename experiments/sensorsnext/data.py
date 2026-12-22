"""CPU-only staging of private research subsets. Do not redistribute archives."""

import hashlib
import io
import time
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import requests
import torch
from hl.data import load, write
from PIL import Image
from sensors02.training import atomic
from sensors1417.data import SITES

from openaerialai.tracks.prepare import digest

PARTS = ("train", "validation", "test")
PINES = "https://huggingface.co/datasets/danaroth/indian_pines/resolve/b96c10a26b7e5a51228aabe5ce03ecb24c24321b/"
SAR = "https://huggingface.co/datasets/dronefreak/HRSID/"
REV = "fe957f2097a264daf07d296fb3a9fd1fa40a2e8f"
PAIR = "https://huggingface.co/datasets/jsonhash/LLVIP/resolve/ac1fd33a71b5b6290638800a724c323f99307152/LLVIP.zip"


def fetch(root, url, sha=None):
    key = hashlib.sha256(url.encode()).hexdigest()
    dst = root / key
    receipt = root / (key + ".json")
    if (
        dst.exists()
        and receipt.exists()
        and digest(dst) == (sha or load(receipt)["sha"])
    ):
        return dst
    for i in range(4):
        try:
            temp = dst.with_suffix(".part")
            with requests.get(url, timeout=(15, 100), stream=True) as response:
                response.raise_for_status()
                with temp.open("wb") as f:
                    for chunk in response.iter_content(2**20):
                        f.write(chunk)
            actual = digest(temp)
            if sha and sha != actual:
                raise ValueError("Bad digest")
            temp.replace(dst)
            write(receipt, {"url": url, "sha": actual})
            return dst
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(3 * 2**i)


def hyperspectral(cache):
    from scipy.io import loadmat

    x = loadmat(
        fetch(
            cache,
            PINES + "Indian_pines_corrected.mat",
            "ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939",
        )
    )["indian_pines_corrected"]
    y = loadmat(
        fetch(
            cache,
            PINES + "Indian_pines_gt.mat",
            "65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c",
        )
    )["indian_pines_gt"]
    if x.shape != (145, 145, 200) or y.shape != x.shape[:2]:
        raise ValueError("Wrong cube")
    # Disjoint blocks with a one-pixel exclusion border, one spectrum per sample.
    r, c = np.indices(y.shape)
    mask = (y > 0) & (r % 10 > 0) & (c % 10 > 0)
    groups = (
        np.random.default_rng(25).permutation(225).reshape(15, 15)[r // 10, c // 10]
    )
    for part, m in zip(
        PARTS,
        [groups < 135, (groups >= 135) & (groups < 180), groups >= 180],
        strict=True,
    ):
        keep = mask & m
        yield (
            part,
            {
                "x": torch.tensor(x[keep].astype("float32") / 10000)[:, None],
                "y": torch.tensor(y[keep].astype("int64") - 1),
            },
            [],
        )


def lidar(cache):
    import laspy
    from scipy.spatial import cKDTree

    for part, area in zip(PARTS, SITES, strict=True):
        base = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/" + area + "/"
        nodes = load(fetch(cache, base + "ept-hierarchy/0-0-0-0.json"))
        names = sorted(
            (k for k in nodes if k.startswith("6-") and nodes[k] >= 2048),
            key=lambda k: (-nodes[k], k),
        )
        clouds = []
        for key in names or sorted(nodes, key=lambda k: -nodes[k]):
            cloud = laspy.read(
                io.BytesIO(fetch(cache, base + "ept-data/" + key + ".laz").read_bytes())
            )
            label = np.asarray(cloud.classification)
            xyz = cloud.xyz
            valid = np.flatnonzero(np.isin(label, [1, 2, 3, 4, 5, 6]))
            if len(valid) < 256:
                continue
            centers = np.random.default_rng(26).choice(
                valid, min(4096, len(valid)), replace=False
            )
            _, near = cKDTree(xyz).query(xyz[centers], k=96)
            delta = xyz[near] - xyz[centers, None]
            clouds.append(
                (
                    delta.transpose(0, 2, 1).astype("float32"),
                    (label[centers] == 2).astype("int64"),
                )
            )
            if len(clouds) >= 6:
                break
        if not clouds:
            raise ValueError("Missing point cloud")
        yield (
            part,
            {
                k: torch.from_numpy(np.concatenate(v))
                for k, v in zip(("x", "y"), zip(*clouds), strict=True)
            },
            [],
        )


def thermal(cache):
    path = fetch(
        cache, PAIR, "b3b55475c093ac54663c467859eb31a82b840b53a7196ad1887cb547e4518b45"
    )
    with ZipFile(path) as z:

        def names(part):
            return sorted(
                Path(n).stem
                for n in z.namelist()
                if "/infrared/" + part + "/" in n and n.endswith(".jpg")
            )

        ids = np.random.default_rng(24).permutation(names("train"))
        test = np.random.default_rng(27).permutation(names("test"))
        seen = set()
        for part, keys in zip(
            PARTS, [ids[:800], ids[800:1000], test[:300]], strict=True
        ):
            images = []
            rows = []
            for key in keys:
                if key in seen:
                    raise ValueError("Duplicate pair")
                seen.add(key)
                size = None
                pieces = []
                split = "test" if part == "test" else "train"
                for source, mode in (("visible", "RGB"), ("infrared", "L")):
                    with Image.open(
                        io.BytesIO(z.read(f"LLVIP/{source}/{split}/{key}.jpg"))
                    ) as im:
                        if size is not None and im.size != size:
                            raise ValueError("Unaligned pair")
                        size = im.size
                        pieces.append(
                            np.asarray(im.convert(mode).resize((512, 384))).reshape(
                                384, 512, -1
                            )
                        )
                boxes = []
                xml = ElementTree.fromstring(
                    z.read("LLVIP/Annotations/" + key + ".xml")
                )
                for obj in xml.findall("object"):
                    l, t, r, b = [
                        float(obj.findtext("bndbox/" + k))
                        for k in ("xmin", "ymin", "xmax", "ymax")
                    ]
                    if r > l and b > t:
                        boxes.append(
                            [
                                1,
                                l * 512 / size[0],
                                t * 384 / size[1],
                                r * 512 / size[0],
                                b * 384 / size[1],
                            ]
                        )
                rows.append({"id": str(key), "boxes": boxes})
                images.append(np.concatenate(pieces, axis=2).transpose(2, 0, 1))
            yield part, {"x": torch.from_numpy(np.stack(images))}, rows


def radar(cache):
    from concurrent.futures import ThreadPoolExecutor

    catalog = load(
        fetch(
            cache,
            "https://huggingface.co/api/datasets/dronefreak/HRSID/revision/"
            + REV
            + "?blobs=true",
        )
    )
    files = {e["rfilename"]: e for e in catalog["siblings"]}

    def get(name):
        return fetch(
            cache,
            SAR + "resolve/" + REV + "/" + name,
            files[name].get("lfs", {}).get("sha256"),
        )

    names = sorted(
        n for n in files if n.startswith("data/images/") and n.endswith(".jpg")
    )
    groups = sorted({Path(n).stem.split("_")[0] for n in names})
    if len(groups) < 6:
        raise ValueError("Insufficient SAR scenes")
    splits = np.split(
        np.random.default_rng(23).permutation(groups),
        [int(0.6 * len(groups)), int(0.8 * len(groups))],
    )

    def read(name):
        with Image.open(get(name)) as im:
            x = np.asarray(im.convert("L").resize((512, 512)))
        label = name.replace("/images/", "/labels/")[:-4] + ".txt"
        boxes = []
        if label not in files:
            raise ValueError("Missing HRSID annotations " + name)
        for line in get(label).read_text().splitlines():
            a = np.array(line.split(), float)[1:]
            if len(a) == 4:
                u, v, w, h = a
                l, t, r, b = u - w / 2, v - h / 2, u + w / 2, v + h / 2
            else:
                xy = a.reshape(-1, 2)
                l, t = xy.min(0)
                r, b = xy.max(0)
            if r > l and b > t:
                boxes.append(
                    [1, *np.clip(np.array([l, t, r, b]) * 512, 0, 512).tolist()]
                )
        return x, {"id": name, "boxes": boxes}

    for part, split, count in zip(PARTS, splits, (600, 150, 200), strict=True):
        keys = [
            n
            for n in names
            if Path(n).stem.split("_")[0] in split
            and n.replace("/images/", "/labels/")[:-4] + ".txt" in files
        ]
        keys = np.random.default_rng(23).permutation(keys)[:count].tolist()
        with ThreadPoolExecutor(4) as pool:
            x, rows = zip(*pool.map(read, keys))
        yield part, {"x": torch.from_numpy(np.stack(x))[:, None]}, list(rows)


def prepare(bank, tasks, source):
    cache = bank / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, fn in [(25, hyperspectral), (26, lidar), (24, thermal), (23, radar)]:
        if key not in tasks and not (key == 24 and 27 in tasks):
            continue
        print("Preparing", key, flush=True)
        marker = bank / f"{key}.ready.json"
        if marker.exists() and load(marker)["source"] == source:  # noqa: SIM102
            if all(
                digest(bank / name) == sha
                for name, sha in load(marker)["files"].items()
            ):
                files.update(load(marker)["files"])
                continue
        outputs = {}
        for part, data, rows in fn(cache):
            if not len(data["x"]) or (rows and not any(r["boxes"] for r in rows)):
                raise ValueError("Empty split")
            stem = f"{key}-{part}"
            atomic(
                {k: v.contiguous() for k, v in data.items()},
                bank / (stem + ".safetensors"),
            )
            write(bank / (stem + ".json"), {"rows": rows})
            for suffix in (".json", ".safetensors"):
                outputs[stem + suffix] = digest(bank / (stem + suffix))
            print(stem, len(data["x"]), flush=True)
        write(marker, {"source": source, "files": outputs})
        files.update(outputs)
    write(bank / "ready.json", {"files": files, "tasks": tasks, "source": source})
