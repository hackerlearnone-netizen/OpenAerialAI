"""Pinned archive preparation. Reuse private inputs without embedding them in notebooks."""

import hashlib
import io
import re
from collections import defaultdict
from pathlib import PurePosixPath
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import torch
from hl.checkpoint import check
from hl.data import AID, AID_HASHES, SOURCES, load, write
from maps.data import WEIGHTS
from PIL import Image
from sensors02.training import atomic
from sensors913.data import copy

from openaerialai.tracks.prepare import digest

from .download import IMAGES, PARTS, UAV, fetch, rgb

LLVIP = (
    "https://huggingface.co/datasets/jsonhash/LLVIP/resolve/ac1fd33a71b5b6290638800a724c323f99307152/LLVIP.zip",
    "b3b55475c093ac54663c467859eb31a82b840b53a7196ad1887cb547e4518b45",
)


def save(bank, key, data, rows):
    tensor = bank / (key + ".safetensors")
    atomic(data, tensor)
    write(bank / (key + ".json"), dict(rows=rows, sha=digest(tensor)))


def aid(bank, deadline):
    path = fetch(bank / "aid.zip", *SOURCES["aid"], deadline)
    seen = set()
    rng = np.random.default_rng(59)
    with ZipFile(path) as z:
        files = {PurePosixPath(p).name.lower(): p for p in z.namelist() if p.lower().endswith(".jpg")}
        for k, tag, sha in zip(PARTS, ("train", "val", "test"), AID_HASHES):
            manifest = fetch(bank / (tag + ".txt"), AID + "aid-" + tag + ".txt", sha, deadline)
            names = [s.lower() for s in manifest.read_text().splitlines()]
            groups = defaultdict(list)
            for name in sorted(names):
                groups[name.rsplit("_", 1)[0]].append(name)
            if len(groups) != 30:
                raise ValueError("Unexpected AID classes")
            rows = []
            for label, names in enumerate(groups.values()):
                rng.shuffle(names)
                hits = []
                for name in names:
                    check(deadline)
                    with Image.open(io.BytesIO(z.read(files[name]))) as im:
                        x = rgb(im, 160)
                    key = hashlib.sha256(x.tobytes()).digest()
                    if key not in seen:
                        seen.add(key)
                        hits.append((x, label, name))
                if len(hits) < 4:
                    raise ValueError("Too few distinct AID examples")
                rows.extend(hits[: len(hits) // 4 * 4] if k == "train" else hits)
            x, y, n = zip(*rows)
            save(bank, "search-" + k, dict(x=torch.from_numpy(np.stack(x)), y=torch.tensor(y)), list(n))
    path.unlink()


def veri_groups(root):
    groups = defaultdict(lambda: defaultdict(list))
    for p in sorted(root.iterdir()):
        m = re.fullmatch(r"(\d+)_c(\d+)_.*\.jpg", p.name, re.I)
        if m:
            groups[int(m[1])][int(m[2])].append(p)
    return {i: g for i, g in groups.items() if len(g) >= 2}


def veri(bank, root, deadline):
    rng = np.random.default_rng(59)
    train = veri_groups(root / "image_train")
    test = veri_groups(root / "image_test")
    if set(train) & set(test) or len(train) < 100 or len(test) < 20:
        raise ValueError("Expected VeRi train and test identities")
    keys = rng.permutation(sorted(train))
    seen = set()
    for part, ids in zip(PARTS, (keys[80:], keys[:80], sorted(test))):
        rows = []
        for label, key in enumerate(ids):
            check(deadline)
            group = (test if part == "test" else train)[key]
            cameras = rng.permutation(sorted(group))
            choices = [(int(c), f) for c in cameras for f in rng.permutation(group[c])]
            # Put one per camera first. Evaluation queries and positives use distinct cameras.
            choices.sort(key=lambda pair: group[pair[0]].index(pair[1]))
            samples = []
            for c, p in choices:
                if part != "train" and any(s[2] == c for s in samples):
                    continue
                with Image.open(p) as im:
                    x = rgb(im, 96)
                h = hashlib.sha256(x.tobytes()).digest()
                if h in seen:
                    continue
                seen.add(h)
                samples.append((x, label, c, p.name))
                if len(samples) == (8 if part == "train" else 10):
                    break
            if len(samples) >= (4 if part == "train" else 2):
                rows.extend(samples[: len(samples) // 4 * 4] if part == "train" else samples)
        if len({r[1] for r in rows}) < 2:
            raise ValueError("Insufficient distinct VeRi samples")
        x, y, c, n = zip(*rows)
        save(
            bank,
            "reid-" + part,
            dict(x=torch.from_numpy(np.stack(x)), y=torch.tensor(y), camera=torch.tensor(c)),
            list(n),
        )


def thermal(bank, deadline):
    path = fetch(bank / "llvip.zip", *LLVIP, deadline)
    with ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if "/infrared/test/" in n and n.endswith(".jpg"))
        if len(names) != 3463:
            raise ValueError("LLVIP split changed")
        rows = []
        images = []
        for name in np.random.default_rng(59).choice(names, 600, replace=False):
            check(deadline)
            stem = PurePosixPath(str(name)).stem
            xml = ElementTree.fromstring(z.read("LLVIP/Annotations/" + stem + ".xml"))
            with Image.open(io.BytesIO(z.read(str(name)))) as im:
                sx, sy = 640 / im.width, 512 / im.height
                images.append(np.asarray(im.convert("L").resize((640, 512), Image.Resampling.BILINEAR)))
            boxes = []
            for obj in xml.findall("object"):
                if obj.findtext("name", "").strip().lower() not in ("person", "pedestrian"):
                    continue
                b = obj.find("bndbox")
                boxes.append(
                    [1]
                    + [
                        float(b.findtext(k)) * scale
                        for k, scale in zip(("xmin", "ymin", "xmax", "ymax"), (sx, sy, sx, sy))
                    ]
                )
            rows.append([stem, boxes])
        if not sum(len(b) for _, b in rows):
            raise ValueError("Missing pedestrian annotations")
        save(bank, "thermal", dict(x=torch.from_numpy(np.stack(images))[:, None]), rows)
    path.unlink()


def frames(bank, splits, deadline):
    path = fetch(bank / IMAGES[0], UAV + IMAGES[0], IMAGES[1], deadline)
    with ZipFile(path) as z:
        for seq in splits["test"]:
            meta = bank / ("full-" + seq + ".json")
            if meta.exists():
                continue
            rows = []
            images = []
            for event in load(bank / (seq + ".json"))["events"]:
                check(deadline)
                frame = event["frame"]
                with Image.open(io.BytesIO(z.read(f"UAV-benchmark-M/{seq}/img{frame:06d}.jpg"))) as im:
                    images.append(np.asarray(im.convert("RGB")).transpose(2, 0, 1))
                rows.append(dict(frame=frame, gt=event["gt"]))
            save(bank, "full-" + seq, dict(x=torch.from_numpy(np.stack(images))), rows)
    path.unlink()


def prepare(bank, source, deadline, prior, vehicle, thermal_root, veri_root, optional, refs):
    if digest(prior / "ready.json") != refs["cpu"]:
        raise ValueError("Use original Vision4b CPU output")
    previous = load(prior / "ready.json")
    splits = previous["splits"]
    assets = {}

    def stage(src, name, sha):
        check(deadline)
        copy(src, bank / name, sha)
        assets[name] = sha

    for seqs in splits.values():
        for seq in seqs:
            for ext in (".json", ".safetensors"):
                name = seq + ext
                stage(prior / name, name, previous["assets"][name])
    name, sha = WEIGHTS["seg"]
    stage(prior / name, name, sha)
    name, sha = WEIGHTS["det"]
    fetch(bank / name, "https://download.pytorch.org/models/" + name, sha, deadline)
    assets[name] = sha
    stage(vehicle / "reid/dual/best.safetensors", "vehicle.safetensors", refs["vehicle"])
    for seed, sha in refs["thermal"].items():
        stage(thermal_root / seed / "detection/frcnn/best.safetensors", seed + ".safetensors", sha)
    detector = "coco"
    if optional:
        detector = load(optional / "summary.json")["drone"]["selected"]
        if detector not in ("native", "tiny"):
            raise ValueError("Unknown detector")
        file = f"drone/{detector}/best.safetensors"
        stage(optional / file, "drone.safetensors", load(optional / "weights.json")[file])
    for task, make, keys in [
        ("search", lambda: aid(bank, deadline), ["search-" + k for k in PARTS]),
        ("reid", lambda: veri(bank, veri_root, deadline), ["reid-" + k for k in PARTS]),
        ("thermal", lambda: thermal(bank, deadline), ["thermal"]),
        ("frames", lambda: frames(bank, splits, deadline), ["full-" + s for s in splits["test"]]),
    ]:
        print("Staging", task, flush=True)
        check(deadline)
        if not all((bank / (key + ".json")).exists() for key in keys):
            make()
        for key in keys:
            meta = bank / (key + ".json")
            tensor = bank / (key + ".safetensors")
            if digest(tensor) != load(meta)["sha"]:
                raise ValueError("Modified " + key)
            assets[meta.name] = digest(meta)
            assets[tensor.name] = digest(tensor)
    write(bank / "ready.json", dict(source=source, assets=assets, splits=splits, detector=detector))
    print("Ready. Save private output. Detector", detector, flush=True)
