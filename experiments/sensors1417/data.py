"""Private CPU staging. Source receipts bind all generated splits to their inputs."""

import hashlib
import io
import pickletools
import time
import zipfile

import numpy as np
import requests
from hl.checkpoint import Pause, check
from hl.data import load, write
from maps.data import WEIGHTS
from PIL import Image
from sensors.data import PARTS
from sensors02 import MOCO, transfer_weights
from sensors34.data import PAN
from sensors68.data import REMOTE
from sensors913.data import copy, store

from openaerialai.tracks.prepare import digest, read


def regions(path):
    # Only inspect string literals and memo references. Never unpickle numpy objects.
    with zipfile.ZipFile(path) as archive:
        stream = io.BytesIO(archive.read("regions.npy"))
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("Unknown array format")
    np.lib.format.read_array_header_1_0(stream)
    memo = {}
    idx = 0
    values = []
    for op, arg, _ in pickletools.genops(stream):
        if op.name == "MEMOIZE":
            idx += 1
        elif op.name == "SHORT_BINUNICODE" and arg in ("frh01", "frh02", "frh03", "frh04"):
            memo[idx] = int(arg[-1])
            values.append(memo[idx])
        elif op.name == "BINGET" and arg in memo:
            values.append(memo[arg])
    if len(values) != 598413 or set(values) != {1, 2, 3, 4}:
        raise ValueError("Unexpected region metadata")
    return np.array(values)


def multi(path, folder, deadline):
    group = regions(path)
    with np.load(path, allow_pickle=False) as z:
        names = z["feature_names"].tolist()
        x, y = z["X"], z["y"]
        if len(set(z["ids"])) != len(y):
            raise ValueError("Duplicate parcel")
    cols = [
        names.index(f"{b}_d{d}")
        for b in ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
        for d in range(1, 362, 15)
    ]
    labels = [0, 1, 2, 3, 5, 7, 8]
    parts = {}
    seen = set()
    rng = np.random.default_rng(1417)
    for split, areas in zip(PARTS, [(1, 2), (3,), (4,)]):
        rows = []
        for a in areas:
            for j, label in enumerate(labels):
                check(deadline)
                for i in rng.permutation(np.flatnonzero((group == a) & (y == label)))[:4000]:
                    key = hashlib.sha256(x[i].tobytes()).digest()
                    if key not in seen:
                        seen.add(key)
                        rows.append((i, j, f"frh0{a}"))
        rng.shuffle(rows)
        ids, t, d = zip(*rows)
        parts[split] = x[list(ids)][:, cols].reshape(-1, 10, 25), np.array(t, np.int64), list(d)
    return store(folder, list(map(str, labels)), parts)


def pan(path, folder, prior, deadline):
    info = load(prior / "ready.json")["tasks"]["pan"]
    labels = info["labels"]
    parts = {}
    seen = set()
    for k in PARTS[:2]:
        x, y = read(prior / "pan", k, info["files"][k])
        parts[k] = x.numpy(), y.numpy(), info["domains"][k]
        seen.update(hashlib.sha256(r.tobytes()).digest() for r in x.numpy())
    rows = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            sensor = name.split("/")[0]
            label = name.rsplit("_", 1)[-1].split(".")[0]
            if sensor not in ("GF1", "IN", "WV2") or "/PAN_1024/" not in name or label not in labels:
                continue
            check(deadline)
            with Image.open(io.BytesIO(z.read(name))) as im:
                if im.size != (1024, 1024) or len(im.getbands()) != 1:
                    raise ValueError(name)
                x = np.asarray(im.convert("F").resize((224, 224), Image.Resampling.BILINEAR))
            key = hashlib.sha256(x.tobytes()).digest()
            if key not in seen:
                seen.add(key)
                rows.append((x, labels.index(label), sensor))
    x, y, d = zip(*rows)
    if set(d) != {"GF1", "IN", "WV2"}:
        raise ValueError("Missing PAN source")
    parts["test"] = np.stack(x)[:, None], np.array(y, np.int64), list(d)
    return store(folder, labels, parts)


def download(cache, url, deadline, expected=None):
    key = hashlib.sha256(url.encode()).hexdigest()
    path = cache / key
    meta = cache / (key + ".json")
    if meta.exists() and path.exists() and digest(path) == (expected or load(meta)["sha"]):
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
                        if f.tell() + len(chunk) > (6 * 1024**3 if expected else 128 * 1024**2):
                            raise ValueError("Oversized asset")
                        f.write(chunk)
            sha = digest(tmp)
            if expected and sha != expected:
                raise ValueError("Source changed " + url)
            tmp.replace(path)
            write(meta, dict(url=url, sha=sha))
            return path
        except Pause:
            raise
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


SITES = ("CA_AlamedaCo_1_2021", "OR_HarneySilver_1_2020", "WA_CentralWildfire_1_D22")


def clouds(cache, folder, deadline):
    import laspy
    from scipy.spatial import cKDTree

    parts = {}
    for k, area in zip(PARTS, SITES):
        base = f"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{area}/"
        nodes = load(download(cache, base + "ept-hierarchy/0-0-0-0.json", deadline))
        # Sample dense local nodes instead of comparing sparsely sampled entire regions.
        keys = sorted(
            (n for n in nodes if n.startswith("6-") and nodes[n] >= 2048), key=lambda n: (-nodes[n], n)
        )
        if not keys:
            keys = sorted(nodes, key=lambda n: (-nodes[n], n))
        rows = []
        total = 0
        for node in keys:
            check(deadline)
            path = download(cache, base + "ept-data/" + node + ".laz", deadline)
            cloud = laspy.read(io.BytesIO(path.read_bytes()))
            cls = np.asarray(cloud.classification)
            valid = (cls > 0) & ~np.isin(cls, [7, 18])
            coords = cloud.xyz[valid]
            if len(coords) < 96:
                continue
            tree = cKDTree(coords[:, :2])
            count = min(len(coords), 20000, 100000 - total)
            ids = np.random.default_rng(1417).choice(len(coords), count, replace=False)
            radius, neighbors = tree.query(coords[ids, :2], k=96)
            delta = coords[neighbors] - coords[ids, None]
            scale = np.maximum(radius[:, -1:], 0.01)
            x = np.concatenate(
                [
                    delta.transpose(0, 2, 1),
                    (radius / scale)[:, None],
                    ((delta[:, :, 2] - delta[:, :, 2].min(1, keepdims=True)) / scale)[:, None],
                ],
                1,
            )
            rows.append((x.astype("float32"), (cls[valid][ids] == 2).astype(np.int64)))
            total += count
            if total >= 100000:
                break
        parts[k] = (
            np.concatenate([x for x, y in rows]),
            np.concatenate([y for x, y in rows]),
            [area] * total,
        )
    return store(folder, ["other", "ground"], parts)


FLOOD = "https://storage.googleapis.com/sen1floods11/v1.1/"
SPLITS = dict(
    train="57be4dc440bf8a526effa77e06d4b8cb7a8484589c0bffa201d8e0f49e994beb",
    valid="04999b82b93e393c32a54ac85b2bf8a18b671f7a6f43a9478b340e8a9b9647fb",
    test="8b598c9438042f3ed8aed4484268387fae1aa5b660882e1c5b4c1218eba63d67",
)


def chips(x, y):
    for i in range(0, 512, 64):
        for j in range(0, 512, 64):
            r = x[:, i : i + 64, j : j + 64]
            a = y[i : i + 64, j : j + 64]
            valid = np.isin(a, [0, 1])
            if valid.mean() < 0.8 or not np.isfinite(r).all() or r.min() < -100:
                continue
            yield r.astype(np.float32), int(a[valid].mean() >= 0.1)


def floods(cache, folder, deadline):
    from rasterio.io import MemoryFile

    parts = {}
    seen = set()
    for split, (key, sha) in zip(PARTS, SPLITS.items()):
        manifest = download(
            cache, FLOOD + f"splits/flood_handlabeled/flood_{key}_data.csv", deadline, sha
        )
        rows = []
        for index, line in enumerate(manifest.read_text().splitlines()):
            if index % 20 == 0:
                print("SAR", split, index, flush=True)
            a, b = line.strip().split(",")
            if a in seen or a.replace("S1Hand", "LabelHand") != b:
                raise ValueError(line)
            seen.add(a)

            def raster(name, group):
                path = download(
                    cache, FLOOD + "data/flood_events/HandLabeled/" + group + "/" + name, deadline
                )
                with MemoryFile(path.read_bytes()) as mem, mem.open() as src:
                    return src.read()

            x, y = raster(a, "S1Hand"), raster(b, "LabelHand")
            if x.shape != (2, 512, 512) or y.shape != (1, 512, 512):
                raise ValueError(line)
            rows.extend((r, label, a.split("_")[0]) for r, label in chips(x, y[0]))
        x, y, d = zip(*rows)
        parts[split] = np.stack(x), np.array(y, np.int64), list(d)
    return store(folder, ["under_10_percent", "water_10_percent"], parts)


def prepare(bank, prior, old, record, work, source, deadline):
    if digest(prior / "ready.json") != record["cpu_sha"]:
        raise ValueError("Attach original Sensors10-13 CPU data")
    assets = {}
    for name, sha in record["weights"].items():
        seed, _, kind, _ = name.split("/")
        dst = f"{seed}-{kind}.safetensors"
        copy(old / name, bank / dst, sha)
        assets[dst] = sha
    name, sha = WEIGHTS["seg"]
    copy(prior / name, bank / name, sha)
    assets[name] = sha
    transfer_weights(bank, deadline)
    assets["moco.pth"] = MOCO
    cache = bank / "cache"
    cache.mkdir(exist_ok=True)
    tasks = {}

    def pinned(name, url, sha):
        print("Fetching", name, flush=True)
        return download(work, url, deadline, sha)

    for task, create in [
        ("multi", lambda: multi(pinned("breizh.npz", *REMOTE["breizh.npz"]), bank / "multi", deadline)),
        (
            "pan",
            lambda: pan(
                pinned(
                    "pan.zip", PAN, "ca679e5918d546ae888f18b00d952865fc708564e3496a48a6f3622f91c800c4"
                ),
                bank / "pan",
                prior,
                deadline,
            ),
        ),
        ("lidar", lambda: clouds(cache, bank / "lidar", deadline)),
        ("sar", lambda: floods(cache, bank / "sar", deadline)),
    ]:
        check(deadline)
        print("Preparing", task, flush=True)
        meta = bank / (task + ".json")
        if not meta.exists():
            write(meta, create())
        tasks[task] = load(meta)
        for split, sha in tasks[task]["files"].items():
            if digest(bank / task / (split + ".safetensors")) != sha:
                raise ValueError("Modified " + task)
        print(tasks[task]["support"], flush=True)
    receipts = {r["url"]: r["sha"] for r in map(load, sorted(cache.glob("*.json")))}
    write(bank / "ready.json", dict(source=source, tasks=tasks, assets=assets, receipts=receipts))
