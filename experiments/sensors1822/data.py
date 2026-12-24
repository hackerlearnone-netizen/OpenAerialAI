"""Private CPU staging for five sensor benchmarks."""

import hashlib

import numpy as np
import torch
from hl.checkpoint import check
from hl.data import load, write
from sensors.data import PARTS
from sensors34.data import HS
from sensors68.data import REMOTE
from sensors913.data import store
from sensors1417.data import FLOOD, SPLITS, download, regions

from openaerialai.tracks.prepare import _save, digest, read


def crops(path, folder, deadline):
    region = regions(path)
    with np.load(path, allow_pickle=False) as z:
        x, y = z["X"], z["y"]
        names = z["feature_names"].tolist()
        if len(set(z["ids"])) != len(y):
            raise ValueError("Repeated parcels")
    cols = [
        names.index(f"{b}_d{d}")
        for b in ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
        for d in range(1, 362, 15)
    ]
    seen = set()
    parts = {}
    rng = np.random.default_rng(1822)
    for k, groups in zip(PARTS, [(1, 3), (4,), (2,)]):
        rows = []
        for a in groups:
            for j in range(9):
                check(deadline)
                for i in rng.permutation(np.flatnonzero((region == a) & (y == j)))[:6000]:
                    key = hashlib.sha256(x[i].tobytes()).digest()
                    if key not in seen:
                        rows.append((i, j, f"frh0{a}"))
                        seen.add(key)
        rng.shuffle(rows)
        ids, t, d = zip(*rows)
        parts[k] = x[list(ids)][:, cols].reshape(-1, 10, 25), np.array(t, np.int64), list(d)
    return store(folder, list(map(str, range(9))), parts)


def pan(prior, info, folder, deadline):
    rows = {k: [] for k in PARTS}
    groups = {}
    for part in PARTS:
        check(deadline)
        x, y = read(prior / "pan", part, info["files"][part])
        for im, label, source in zip(x.numpy(), y.tolist(), info["domains"][part], strict=True):
            entry = (im, label, source)
            if part != "test":
                rows[part].append(entry)
            elif source == "IN":
                rows["test"].append(entry)
            else:
                groups.setdefault((source, label), []).append(entry)
    rng = np.random.default_rng(1822)
    for subset in groups.values():
        rng.shuffle(subset)
        cut = max(1, int(0.75 * len(subset)))
        rows["train"].extend(subset[:cut])
        rows["validation"].extend(subset[cut:])
    parts = {}
    for k, items in rows.items():
        rng.shuffle(items)
        x, y, d = zip(*items)
        a = np.stack(x)
        lo, hi = np.percentile(a, [2, 98], axis=(2, 3), keepdims=True)
        a = np.clip((a - lo) / np.maximum(hi - lo, 1e-6), 0, 1).astype("float32")
        parts[k] = a, np.array(y, np.int64), list(d)
    return store(folder, info["labels"], parts)


def geometry(x):
    # Height relative to the query, normalized by a robust local radius.
    radius = x[:, :2].norm(dim=1)
    scale = radius[:, 47:48].clamp_min(0.01)
    z = x[:, 2] / scale
    r = radius / scale
    slope = z / (r + 0.05)
    return torch.stack([r, z, z - z.amin(1, keepdim=True), slope, (z > 0).float()], 1).clamp(-10, 10)


def lidar(prior, info, folder, deadline):
    parts = {}
    diag = {}
    for k in PARTS:
        x, y = read(prior / "lidar", k, info["files"][k])
        chunks = []
        for batch in x.split(2048):
            check(deadline)
            chunks.append(geometry(batch))
        diag[k] = dict(
            ground_fraction=float(y.float().mean()),
            radius48=x[:, :2, 47].norm(dim=1).quantile(torch.tensor([0.1, 0.5, 0.9])).tolist(),
            vertical_span=(x[:, 2].amax(1) - x[:, 2].amin(1))
            .quantile(torch.tensor([0.1, 0.5, 0.9]))
            .tolist(),
        )
        parts[k] = torch.cat(chunks).numpy(), y.numpy(), info["domains"][k]
    return dict(**store(folder, info["labels"], parts), diagnostics=diag)


def flood(prior, receipts, cache, folder, deadline):
    from rasterio.io import MemoryFile

    folder.mkdir(exist_ok=True)

    def asset(url):
        check(deadline)
        expected = receipts[url]
        p = prior / "cache" / hashlib.sha256(url.encode()).hexdigest()
        if p.is_file() and digest(p) == expected:
            return p
        return download(cache, url, deadline, expected)

    info = dict(labels=["dry", "water"], files={}, domains={}, support={})
    seen = set()
    for part, key in zip(PARTS, SPLITS):
        rows = asset(FLOOD + f"splits/flood_handlabeled/flood_{key}_data.csv").read_text().splitlines()
        data = []
        for i, line in enumerate(rows):
            if i % 30 == 0:
                print("Flood", part, i, flush=True)
            a, b = line.strip().split(",")
            if a in seen or a.replace("S1Hand", "LabelHand") != b:
                raise ValueError(line)
            seen.add(a)

            def raster(group, name):
                p = asset(FLOOD + f"data/flood_events/HandLabeled/{group}/{name}")
                with MemoryFile(p.read_bytes()) as mem, mem.open() as src:
                    return src.read()

            x = raster("S1Hand", a)
            y = raster("LabelHand", b)[0]
            if x.shape != (2, 512, 512) or y.shape != (512, 512):
                raise ValueError(line)
            valid = np.isfinite(x).all(0) & (x.min(0) > -100) & np.isin(y, [0, 1])
            x = (
                np.nan_to_num(np.clip(x, -35, 5))
                .astype("float32")
                .reshape(2, 256, 2, 256, 2)
                .mean((2, 4))
            )
            y = np.where(valid.reshape(256, 2, 256, 2).all((1, 3)), y[::2, ::2], 255).astype("uint8")
            if (y != 255).any():
                data.append((x, y, a.split("_")[0]))
        x, y, d = zip(*data)
        y = torch.from_numpy(np.stack(y))
        info["domains"][part] = list(d)
        info["support"][part] = [int((y == j).sum()) for j in range(2)]
        if not min(info["support"][part]):
            raise ValueError("Missing water or dry labels")
        info["files"][part] = _save(folder, part, torch.from_numpy(np.stack(x)), y)
    return info


SALINAS = {
    "Salinas_corrected.mat": "2a745377a77369bd5a9d430c722f0bf5e0d0ffc1",
    "Salinas_gt.mat": "a0781d95c9fa20bb3c31751a0cf24b7dc09be65b",
}


def unshared_spectra(spectra, ids):
    """Exclude every occurrence of a spectrum shared by different folds."""
    _, group = np.unique(spectra, axis=0, return_inverse=True)
    group = group.reshape(-1)
    lo = np.full(len(group), 3)
    hi = np.full(len(group), -1)
    np.minimum.at(lo, group, ids)
    np.maximum.at(hi, group, ids)
    return (lo == hi)[group]


def hyper(cache, folder, deadline):
    from scipy.io import loadmat

    arrays = []
    for name, sha in SALINAS.items():
        path = download(cache, HS + name, deadline)
        raw = path.read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest() != sha:
            raise ValueError("Changed Salinas source")
        arrays.append(
            next(v for k, v in loadmat(path, appendmat=False).items() if not k.startswith("_"))
        )
    x, y = arrays
    if x.shape != (512, 217, 204) or y.shape != x.shape[:2]:
        raise ValueError("Unexpected Salinas shape")
    i, j = np.nonzero(y)
    labels = y[i, j].astype(np.int64) - 1
    blocks = (i // 5) * 100 + j // 5
    rng = np.random.default_rng(1822)
    for _ in range(100):
        ids = rng.choice(3, size=int(blocks.max() + 1), p=[0.6, 0.2, 0.2])[blocks]
        if all(len(np.unique(labels[ids == k])) == 16 for k in range(3)):
            break
    keep = unshared_spectra(x[i, j], ids)
    removed = {part: int(((ids == k) & ~keep).sum()) for k, part in enumerate(PARTS)}
    print("Salinas cross-split removals", removed, flush=True)
    parts = {}
    for k, part in enumerate(PARTS):
        mask = (ids == k) & keep
        parts[part] = (
            x[i[mask], j[mask]].astype("float32")[:, :, None],
            labels[mask],
            ["Salinas"] * int(mask.sum()),
        )
    info = store(folder, [str(k) for k in range(1, 17)], parts)
    info["diagnostics"] = {"excluded_cross_split": removed}
    return info


def prepare(bank, prior, record, source, deadline):
    if digest(prior / "ready.json") != record["cpu_sha"]:
        raise ValueError("Attach the original Sensors14-17 CPU output")
    previous = load(prior / "ready.json")
    cache = bank / "cache"
    cache.mkdir(exist_ok=True)
    url, sha = REMOTE["breizh.npz"]
    tasks = {}
    for key, create in [
        ("multi", lambda: crops(download(cache, url, deadline, sha), bank / "multi", deadline)),
        ("pan", lambda: pan(prior, previous["tasks"]["pan"], bank / "pan", deadline)),
        ("lidar", lambda: lidar(prior, previous["tasks"]["lidar"], bank / "lidar", deadline)),
        ("sar", lambda: flood(prior, previous["receipts"], cache, bank / "sar", deadline)),
        ("hyper", lambda: hyper(cache, bank / "hyper", deadline)),
    ]:
        check(deadline)
        print("Preparing", key, flush=True)
        meta = bank / (key + ".json")
        if not meta.exists():
            write(meta, create())
        info = load(meta)
        for part, expected in info["files"].items():
            if digest(bank / key / (part + ".safetensors")) != expected:
                raise ValueError("Changed split " + key)
        tasks[key] = info
        print(info["support"], flush=True)
    write(bank / "ready.json", dict(tasks=tasks, assets={}, source=source, parent=record["cpu_sha"]))
    print("Ready. Save all private outputs.", flush=True)
