"""CPU staging for Sensors09-13. All observed test sources stay out of model selection."""

import io
import shutil
from hashlib import sha256

import numpy as np
import torch
from hl.checkpoint import check
from hl.data import fetch, load, write
from maps.data import WEIGHTS
from PIL import Image, ImageDraw
from sensors.data import PARTS
from sensors34 import SEEDS
from sensors34.data import get
from sensors68.data import REMOTE

from openaerialai.tracks.prepare import _save, digest, read

FLIR = {
    "train": (
        "train-00000-of-00001-f9046a472e12c19a.parquet",
        "9e0304f11a6b8240e6bac440351d0771c90334254d9e622dde2c74aca1f2aab3",
    ),
    "validation": (
        "validation-00000-of-00001-0e03b58b35fd7419.parquet",
        "fda52568fd1f4e08e1eda8080e650ba0ce0c75e291f7053481034391e554c672",
    ),
}


def copy(src, dst, sha):
    dst.parent.mkdir(exist_ok=True, parents=True)
    if not dst.exists() or digest(dst) != sha:
        shutil.copyfile(src, dst)
    if digest(dst) != sha:
        raise ValueError("Changed source " + src.name)


def store(folder, labels, parts):
    folder.mkdir(exist_ok=True)
    info = dict(labels=labels, files={}, domains={}, support={})
    seen = set()
    for split in PARTS:
        x, y, domain = parts[split]
        if not np.isfinite(x).all() or len(domain) != len(y) or set(y) != set(range(len(labels))):
            raise ValueError("Bad split " + split)
        hashes = {sha256(row.tobytes()).digest() for row in x}
        if hashes & seen:
            raise ValueError("Identical examples cross splits")
        seen.update(hashes)
        info["support"][split] = np.bincount(y).tolist()
        info["domains"][split] = domain
        info["files"][split] = _save(folder, split, torch.from_numpy(x), torch.from_numpy(y))
    return info


def clouds(work, folder, deadline):
    import laspy
    from scipy.spatial import cKDTree

    parts = {}
    for name in ("Megaplot.laz", "MixedConifer.laz"):
        cloud = laspy.read(get(work, name, deadline))
        xyz = cloud.xyz
        west = xyz[:, 0] < np.quantile(xyz[:, 0], 0.8)
        for split, mask in (
            [("train", west), ("validation", ~west)]
            if name == "Megaplot.laz"
            else [("test", np.ones(len(xyz), bool))]
        ):
            coords = xyz[mask]
            tree = cKDTree(coords[:, :2])
            x = np.empty((len(coords), 5, 96), np.float32)
            for start in range(0, len(coords), 2048):
                check(deadline)
                c = coords[start : start + 2048]
                radius, ids = tree.query(c[:, :2], k=96)
                delta = coords[ids] - c[:, None]
                scale = np.maximum(radius[:, -1:], 0.01)
                x[start : start + len(c)] = np.concatenate(
                    [
                        delta.transpose(0, 2, 1),
                        (radius / scale)[:, None],
                        ((delta[:, :, 2] - delta[:, :, 2].min(1, keepdims=True)) / scale)[:, None],
                    ],
                    1,
                )
            y = (np.asarray(cloud.classification)[mask] == 2).astype(np.int64)
            parts[split] = (x, y, ["lidar"] * len(y))
    return store(folder, ["other", "ground"], parts)


def pan(old, folder, record):
    info = load(old / "ready.json")
    if (
        digest(old / "ready.json") != record["cpu_sha"]
        or info["version"] != "03"
        or info["source"] != record["cpu_source"]
    ):
        raise ValueError("Attach Sensors03 CPU output")
    rows = {k: [] for k in PARTS}
    rng = np.random.default_rng(913)
    for sensor, keys in [("WV3", PARTS[:2]), ("WV4", PARTS[2:])]:
        arrays = [read(old / "pan", k, info["tasks"]["pan"]["files"][k]) for k in keys]
        x, y = [torch.cat(a).numpy() for a in zip(*arrays)]
        for label in range(3):
            ids = rng.permutation(np.flatnonzero(y == label))
            for split, group in zip(PARTS, np.split(ids, [int(0.6 * len(ids)), int(0.8 * len(ids))])):
                rows[split].extend((x[i], label, sensor) for i in group)
    parts = {}
    for split, r in rows.items():
        rng.shuffle(r)
        x, y, domain = zip(*r)
        parts[split] = np.stack(x), np.array(y, dtype=np.int64), list(domain)
    return store(folder, info["tasks"]["pan"]["labels"], parts)


def multispectral(work, folder, deadline):
    url, sha = REMOTE["breizh.npz"]
    path = work / "breizh.npz"
    fetch(url, path, sha, deadline)
    with np.load(path, allow_pickle=False) as z:
        names = z["feature_names"].tolist()
        y = z["y"]
        if len(set(z["ids"])) != len(y):
            raise ValueError("Duplicate parcel")
        x = z["X"]
    cols = [
        names.index(f"{b}_d{day}")
        for b in ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
        for day in range(1, 362, 15)
    ]
    red, nir = x[:, cols[50:75]], x[:, cols[150:175]]
    ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
    valid = np.isfinite(ndvi).all(1) & (np.abs(ndvi) <= 1.001).all(1)
    labels = [0, 1, 2, 3, 5, 7, 8]
    rng = np.random.default_rng(68)
    rows = {k: [] for k in PARTS}
    for j, label in enumerate(labels):
        ids = rng.permutation(np.flatnonzero(valid & (y == label)))[:1000]
        for key, g in zip(PARTS, np.split(ids, [700, 850])):
            rows[key].extend((i, j) for i in g)
    parts = {}
    for k, r in rows.items():
        rng.shuffle(r)
        ids, t = zip(*r)
        parts[k] = x[list(ids)][:, cols].reshape(-1, 10, 25), np.array(t, np.int64), ["S2"] * len(r)
    return store(folder, list(map(str, labels)), parts)


def thermal_split(path, bank, key, seen, deadline):
    import pyarrow.parquet as pq

    limit = 1500 if key == "train" else 300
    x = np.empty((limit, 1, 512, 640), np.uint8)
    rows = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=24):
        check(deadline)
        for r in batch.to_pylist():
            with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                w, h = im.size
                if (w, h) != (r["width"], r["height"]):
                    raise ValueError("Bad FLIR shape")
                a = np.asarray(im.convert("L").resize((640, 512), Image.Resampling.BILINEAR))
            code = sha256(a.tobytes()).digest()
            if code in seen:
                continue
            seen.add(code)
            boxes = []
            obj = r["objects"]
            for c, (l, t, u, v) in zip(obj["category"], obj["bbox"], strict=True):
                cls = {4: 1, 2: 2, 1: 3}.get(c)
                l, t, right, bottom = max(0, l), max(0, t), min(w, l + u), min(h, t + v)
                if cls and right > l and bottom > t:
                    boxes.append([cls, l * 640 / w, t * 512 / h, right * 640 / w, bottom * 512 / h])
            x[len(rows), 0] = a
            rows.append([str(r["image_id"]), boxes])
            if len(rows) == limit:
                break
        if len(rows) == limit:
            break
    if {b[0] for _, boxes in rows for b in boxes} != {1, 2, 3}:
        raise ValueError("Missing FLIR class")
    name = "flir_" + key
    write(bank / (name + ".json"), rows)
    return dict(
        images=_save(bank, name, torch.from_numpy(x[: len(rows)].copy()), torch.arange(len(rows))),
        boxes=digest(bank / (name + ".json")),
        count=len(rows),
    )


def diagnostics(bank, info):
    report = {}
    for name, meta in info.items():
        x, _ = read(bank, name, meta["images"])
        rows = load(bank / (name + ".json"))
        counts = [0] * 4
        for _, boxes in rows:
            for c, *box in boxes:
                if not np.isfinite(box).all() or box[0] >= box[2] or box[1] >= box[3]:
                    raise ValueError("Invalid box")
                counts[c - 1] += 1
        report[name] = dict(
            images=len(rows),
            counts=counts,
            mean=float(x[:, 0, ::8, ::8].float().mean()),
            sd=float(x[:, 0, ::8, ::8].float().std()),
        )
        if name in ("train", "flir_train"):
            for i in range(min(3, len(rows))):
                im = Image.fromarray(x[i, 0].numpy()).convert("RGB")
                draw = ImageDraw.Draw(im)
                for c, *box in rows[i][1]:
                    draw.rectangle(box, outline="yellow")
                    draw.text(box[:2], str(c), fill="red")
                im.save(bank / f"{name}-{i}.png")
        del x
    write(bank / "diagnostics.json", report)


IMAGENET = {
    "mobile": "mobilenet_v3_small-047dcff4.pth",
    "efficient": "efficientnet_b0_rwightman-7f5810bc.pth",
}


def prepare(bank, prior, old, panbank, record, work, source, deadline, thermal):
    base = record["runs"]
    if load(prior / "ready.json") != base["cpu"] or load(old / "weights.json") != base["weights"]:
        raise ValueError("Attach the original Sensors06-08 CPU and GPU outputs")
    bank.mkdir(exist_ok=True, parents=True)
    tasks = {}
    files = {}

    def asset(src, name, sha):
        copy(src, bank / name, sha)
        files[name] = sha

    for task in ("sar", "crop"):
        info = base["cpu"]["tasks"][task]
        tasks[task] = info
        for part, sha in info["files"].items():
            name = f"{task}/{part}.safetensors"
            asset(prior / name, name, sha)
    for name in ["config.json", "model.safetensors", "small-config.json", "small-model.safetensors"]:
        asset(prior / name, name, REMOTE[name][1])
    for tag in ("seg", "det") if thermal else ("seg",):
        name, sha = WEIGHTS[tag]
        asset(prior / name, name, sha)
    for seed in SEEDS:
        for task, kind in [("sar", "imagenet"), ("crop", "tiny"), ("crop", "small")] + (
            [("detection", "frcnn")] if thermal else []
        ):
            key = f"{seed}/{task}/{kind}/best.safetensors"
            asset(old / key, f"{seed}-{task}-{kind}.safetensors", base["weights"][key])
    for name in IMAGENET.values():
        check(deadline)
        prefix = name.split("-")[-1].split(".")[0]
        path = bank / name
        if not path.exists() or not digest(path).startswith(prefix):
            torch.hub.download_url_to_file(
                "https://download.pytorch.org/models/" + name, str(path), hash_prefix=prefix
            )
        files[name] = digest(path)

    def cached(task, create):
        meta = bank / (task + "-index.json")
        if meta.exists():
            result = load(meta)
            if result["source"] == source:
                return result["info"]
        check(deadline)
        print("Preparing", task, flush=True)
        info = create()
        write(meta, dict(source=source, info=info))
        return info

    tasks["lidar"] = cached("lidar", lambda: clouds(work, bank / "lidar", deadline))
    tasks["pan"] = cached("pan", lambda: pan(panbank, bank / "pan", record))
    tasks["multi"] = cached("multi", lambda: multispectral(work, bank / "multi", deadline))
    if thermal:
        info = dict(record["hit"])
        info["flir"] = base["cpu"]["tasks"]["flir"]
        seen = set()
        for part, meta in info.items():
            for suffix, key in [(".json", "boxes"), (".safetensors", "images")]:
                asset(prior / (part + suffix), part + suffix, meta[key])
            x, _ = read(bank, part, meta["images"])
            seen.update(sha256(t.numpy().tobytes()).digest() for t in x)
            del x
        for part in ("validation", "train"):

            def create():
                name, sha = FLIR[part]
                path = work / name
                fetch(REMOTE["flir.parquet"][0].rsplit("/", 1)[0] + "/" + name, path, sha, deadline)
                return thermal_split(path, bank, part, seen, deadline)

            key = "flir_" + part
            info[key] = cached(key, create)
            x, _ = read(bank, key, info[key]["images"])
            seen.update(sha256(t.numpy().tobytes()).digest() for t in x)
            del x
        diagnostics(bank, info)
        tasks["detection"] = info
    for task, info in tasks.items():
        if task == "detection":
            continue
        for part, sha in info["files"].items():
            if digest(bank / task / (part + ".safetensors")) != sha:
                raise ValueError("Damaged split " + task)
        print(task, info["support"], flush=True)
    write(bank / "ready.json", dict(source=source, tasks=tasks, assets=files))
    print("Ready for Sensors09-13. Save the entire private output.", flush=True)
