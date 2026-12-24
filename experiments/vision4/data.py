"""Private, resumable scene and UAV vehicle benchmark staging."""

import io
from hashlib import sha256
from collections import defaultdict
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import requests
import torch
from hl.checkpoint import check
from hl.data import load, write
from maps.data import WEIGHTS
from PIL import Image
from sensors02.training import atomic

from openaerialai.landcover_data import EXTERNAL
from openaerialai.tracks.prepare import digest

UC = "https://huggingface.co/datasets/torchgeo/ucmerced/resolve/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip"
UAV = "https://huggingface.co/datasets/vanthanh/UAVDT-Benchmark-M/resolve/ad1cfbe161c183cfdee26f6c42c6fff6552a54dc/"
IMAGES = ("UAV-benchmark-M.zip", "e82675c938e4e6bd65b4533dba2fb6a028e3e60bd3577cc2f3031504bd585b08")
ANNOT = (
    "UAV-benchmark-MOTD_v1.0.zip",
    "1e565da8c2a035bf1e56b1322de76c74b73702ea3b0f918f45debf69c2b26799",
)
PARTS = ("train", "validation", "test")


def fetch(path, url, sha, deadline):
    if path.exists() and digest(path) == sha:
        return path
    tmp = path.with_suffix(".partial")
    print("Fetching", path.name, flush=True)
    for attempt in range(4):
        check(deadline)
        start = tmp.stat().st_size if tmp.exists() else 0
        if start and digest(tmp) == sha:
            tmp.replace(path)
            return path
        try:
            with requests.get(
                url, headers={"Range": f"bytes={start}-"} if start else {}, stream=True, timeout=90
            ) as r:
                if r.status_code == 416:
                    tmp.unlink(missing_ok=True)
                    continue
                r.raise_for_status()
                if not r.url.startswith("https://"):
                    raise ValueError("Unexpected redirect")
                if r.status_code == 206 and not r.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-"
                ):
                    raise ValueError("Wrong byte range")
                with tmp.open("ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(2**20):
                        check(deadline)
                        if f.tell() + len(chunk) > 7 * 1024**3:
                            raise ValueError("Oversized source")
                        f.write(chunk)
            if digest(tmp) != sha:
                tmp.unlink()
                raise ValueError("SHA mismatch " + path.name)
            tmp.replace(path)
            return path
        except requests.RequestException:
            if attempt == 3:
                raise
    raise ValueError("Incomplete download " + path.name)


def rgb(im, side):
    return np.asarray(im.convert("RGB").resize((side, side), Image.Resampling.BILINEAR)).transpose(
        2, 0, 1
    )


def unique_scenes(groups):
    # Keep one per class in seeded order. Exclude conflicting labels entirely.
    owners = defaultdict(set)
    for label, rows in enumerate(groups):
        for code, _, _ in rows:
            owners[code].add(label)
    for label, rows in enumerate(groups):
        seen = set()
        kept = []
        for code, tile, name in rows:
            if code not in seen and len(owners[code]) == 1:
                seen.add(code)
                kept.append((tile, name))
        n = len(kept)
        if n <= 40:
            raise ValueError("Too few distinct scenes for training")
        if n < len(rows):
            print("Scene class", label, "removed", len(rows) - n, flush=True)
        for i, (tile, name) in enumerate(kept):
            yield tile, label, 0 if i < n - 40 else 1 if i < n - 20 else 2, name


def scenes(path, deadline):
    rng = np.random.default_rng(404)
    candidates = []
    with ZipFile(path) as z:
        groups = defaultdict(list)
        for name in z.namelist():
            if "/Images/" in name and name.lower().endswith(".tif"):
                groups[PurePosixPath(name).parent.name].append(name)
        if len(groups) != 21:
            raise ValueError("Missing scene classes")
        for key in sorted(groups):
            candidates.append([])
            if len(groups[key]) != 100:
                raise ValueError(key)
            for name in rng.permutation(sorted(groups[key])):
                check(deadline)
                with Image.open(io.BytesIO(z.read(str(name)))) as im:
                    tile = rgb(im, 160)
                candidates[-1].append((sha256(tile.tobytes()).digest(), tile, str(name)))
    tiles, labels, parts, names = zip(*unique_scenes(candidates))
    return dict(
        x=torch.from_numpy(np.stack(tiles)), y=torch.tensor(labels), split=torch.tensor(parts)
    ), list(names)


def partition(seq, has_detector):
    if seq[1:3] in ("02", "06"):
        return "validation" if has_detector else None
    if seq[1:3] in ("08", "10", "13"):
        return "test" if has_detector else None
    return None if has_detector else "train"


def parse(blob, det=False):
    rows = defaultdict(list)
    for line in blob.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        frame, track, x, y, w, h, score = map(float, line.strip().split(",")[:7])
        if w < 3 or h < 3 or (det and score < 0.5) or (not det and track < 0):
            continue
        rows[int(frame)].append([int(track), x, y, w, h])
    return rows


def sample_tracks(tracks):
    selected = []
    for ident, rows in sorted(tracks.items()):
        if len(rows) < 4 or rows[-1][0] - rows[0][0] < 24:
            continue
        # The first observation is the query. All gallery frames are at least 20 frames later.
        gallery = [r for r in rows if r[0] >= rows[0][0] + 20]
        if len(gallery) < 3:
            continue
        selected.append([rows[0]] + [gallery[i] for i in np.linspace(0, len(gallery) - 1, 3, dtype=int)])
    return selected


def clip(video, seq, frames, truth, boxes, deadline):
    times = sorted(frames)
    start = max(0, (len(times) - 240) // 2)
    times = times[start : start + 240 : 3]
    crops = []
    events = []
    tracks = defaultdict(list)

    def crop(box):
        _, x, y, w, h = box
        a, b = max(0, int(x)), max(0, int(y))
        c, d = min(im.width, int(x + w)), min(im.height, int(y + h))
        if c <= a or d <= b:
            return None
        crops.append(rgb(im.crop((a, b, c, d)), 96))
        return len(crops) - 1

    for t in times:
        check(deadline)
        with Image.open(io.BytesIO(video.read(frames[t]))) as im:
            gt = truth.get(t, [])
            ids = []
            for row in gt:
                index = crop(row)
                if index is not None:
                    tracks[row[0]].append([t, index])
                    if boxes is None:
                        ids.append([index, *row])
            if boxes is not None:
                for row in boxes.get(t, []):
                    index = crop(row)
                    if index is not None:
                        ids.append([index, *row])
            events.append(dict(frame=t, gt=gt, detections=ids))
    x = np.stack(crops) if crops else np.empty((0, 3, 96, 96), np.uint8)
    return dict(x=torch.from_numpy(x)), dict(sequence=seq, events=events, tracks=sample_tracks(tracks))


def prepare(bank, source, deadline):
    assets = {}
    name, sha = WEIGHTS["seg"]
    fetch(bank / name, "https://download.pytorch.org/models/" + name, sha, deadline)
    assets[name] = sha
    if not (bank / "search.json").exists():
        path = fetch(bank / "uc.zip", UC, EXTERNAL, deadline)
        data, names = scenes(path, deadline)
        atomic(data, bank / "search.safetensors")
        write(bank / "search.json", dict(names=names, sha=digest(bank / "search.safetensors")))
        del data
        path.unlink()

    def verify(key):
        meta = bank / (key + ".json")
        info = load(meta)
        tensor = bank / (key + ".safetensors")
        if digest(tensor) != info["sha"]:
            raise ValueError("Modified " + key)
        assets[meta.name] = digest(meta)
        assets[tensor.name] = info["sha"]
        return info

    verify("search")
    if (bank / "ready.json").exists():
        for names in load(bank / "ready.json")["splits"].values():
            for key in names:
                verify(key)
        if assets != load(bank / "ready.json")["assets"]:
            raise ValueError("Changed CPU output")
        return
    files = [fetch(bank / n, UAV + n, sha, deadline) for n, sha in (ANNOT, IMAGES)]
    splits = {p: [] for p in PARTS}
    support = defaultdict(int)
    with ZipFile(files[0]) as labels, ZipFile(files[1]) as video:
        frames = defaultdict(dict)
        for name in video.namelist():
            p = PurePosixPath(name)
            if p.suffix == ".jpg" and p.stem.startswith("img"):
                frames[p.parent.name][int(p.stem[3:])] = name
        det = {
            PurePosixPath(p).stem: p
            for p in labels.namelist()
            if "/RES_DET/det_FRCNN/" in p and p.endswith(".txt")
        }
        if len(det) != 20 or len(frames) != 50:
            raise ValueError("Unexpected UAVDT archive")
        for seq in sorted(frames):
            check(deadline)
            part = partition(seq, seq in det)
            if not part:
                continue
            meta = bank / (seq + ".json")
            if not meta.exists():
                gt = parse(labels.read(f"UAV-benchmark-MOTD_v1.0/GT/{seq}_gt.txt"))
                boxes = None if part == "train" else parse(labels.read(det[seq]), True)
                data, info = clip(video, seq, frames[seq], gt, boxes, deadline)
                file = bank / (seq + ".safetensors")
                atomic(data, file)
                write(meta, dict(**info, sha=digest(file)))
            info = verify(seq)
            support[part] += len(info["tracks"])
            splits[part].append(seq)
            print(part, seq, len(info["tracks"]), "Re-ID tracks", flush=True)
    if any(support[k] < 2 for k in PARTS):
        raise ValueError("Insufficient vehicle tracks")
    write(bank / "ready.json", dict(source=source, assets=assets, splits=splits, support=dict(support)))
    for file in files:
        file.unlink()
    print("Ready. Save private CPU output.", dict(support), flush=True)
