"""Prepare native-scale training crops while leaving the Maps01 split untouched."""

import io
import random
from pathlib import PurePosixPath
from zipfile import ZipFile

import torch
from PIL import Image
from hl.checkpoint import check
from hl.data import fetch, load, write
from maps.data import WIDTH, HEIGHT, SOURCE, letterbox
from maps.models import build
from safetensors.torch import load_file
from openaerialai.tracks.common import restore
from openaerialai.tracks.prepare import digest, _publish

PARENTS = {
    "drone": "72253d40b7e2d505233fa2719fdee6c240270a9f11b074a622771b658b05ab44",
    "land": "f4e3ec7b5c5b2c846a44edd054e1d0357c86ab6dfa48f764ac2f13e250503d0b",
    "burn": "c560157525a40d316cf0f86759b45a16092ba5e03356777398d2079005952a44",
}


def parent(bank, task):
    model = build(task, bank)
    path = bank.parent / "runs/maps01" / task / "best.safetensors"
    if digest(path) != PARENTS[task]:
        raise ValueError("Wrong Maps01 weights for " + task)
    restore(model, load_file(str(path)))
    return model


def crop(im, text, index):
    rng = random.Random(20261221 + index)
    rows = [list(map(int, line.strip().split(",")[:6])) for line in text.splitlines() if line.strip()]
    valid = [r for r in rows if r[4] and 1 <= r[5] <= 10 and min(r[2:4]) > 0]
    trucks = [r for r in valid if r[5] == 6]
    if valid:
        a, b, w, h, *_ = rng.choice(
            trucks or sorted(valid, key=lambda r: r[2] * r[3])[: max(1, len(valid) // 2)]
        )
        cx, cy = a + w // 2, b + h // 2
    else:
        cx, cy = im.width // 2, im.height // 2
    left = max(0, min(im.width - WIDTH, cx - rng.randint(WIDTH // 3, 2 * WIDTH // 3)))
    top = max(0, min(im.height - HEIGHT, cy - rng.randint(HEIGHT // 3, 2 * HEIGHT // 3)))
    tile = im.crop((left, top, min(im.width, left + WIDTH), min(im.height, top + HEIGHT)))
    annotations = []
    for x, y, w, h, ok, cls in rows:
        x -= left
        y -= top
        visible = max(0, min(x + w, tile.width) - max(x, 0)) * max(
            0, min(y + h, tile.height) - max(y, 0)
        )
        if visible:
            annotations.append(f"{x},{y},{w},{h},{int(bool(ok) and 2 * visible >= w * h)},{cls}")
    return letterbox(tile, "\n".join(annotations))


def pack(local, bank, rows, deadline):
    url, sha = SOURCE["train"]
    archive = local / "train.zip"
    parts = []
    from contextlib import ExitStack

    with ExitStack() as stack:
        z = None
        for start in range(0, len(rows), 512):
            check(deadline)
            name = f"tiles-{start:05d}"
            manifest = bank / (name + ".json")
            if not manifest.exists():
                if z is None:
                    fetch(url, archive, sha, deadline)
                    z = stack.enter_context(ZipFile(archive))
                    paths = {
                        PurePosixPath(p).stem: PurePosixPath(p)
                        for p in z.namelist()
                        if p.endswith(".jpg") and PurePosixPath(p).parent.name == "images"
                    }
                result = []
                packed = local / (name + ".bin")
                with packed.open("wb") as f:
                    for i in range(start, min(start + 512, len(rows)), 2):
                        check(deadline)
                        key = rows[i][0]
                        path = paths[key]
                        ann = path.parent.parent / "annotations" / (key + ".txt")
                        with Image.open(io.BytesIO(z.read(str(path)))) as im:
                            x, boxes, shape = crop(im, z.read(str(ann)).decode("utf-8-sig"), i)
                        f.write(x.contiguous().numpy().tobytes())
                        result.append([key, boxes, shape])
                _publish(packed, bank / packed.name)
                write(manifest, dict(rows=result, sha=digest(packed), file=packed.name, archive=sha))
            parts.append(load(manifest))
            print("Prepared", name, flush=True)
    write(bank / "tiles.json", parts)


def prepare(root, local, deadline, source):
    if torch.cuda.is_available():
        raise RuntimeError("Use CPU")
    torch.set_num_threads(2)
    old = root / "maps-v1/data"
    bank = root / "maps23-v1/data"
    bank.mkdir(exist_ok=True, parents=True)
    local.mkdir(exist_ok=True, parents=True)
    ready = load(old / "ready.json")
    prior = load(old.parent / "runs/maps01/summary.json")
    if load(old.parent / "runs/maps01/identity.json")["ready"] != ready:
        raise ValueError("Changed Maps01 bank")
    for task, sha in PARENTS.items():
        if prior[task]["fit"]["sha"] != sha:
            raise ValueError("Use the measured Maps01 run")
        model = parent(old, task)
        with torch.no_grad():
            model(torch.zeros(1, 6 if task == "burn" else 3, 128, 128))
        del model
        print("Restored Maps01", task, flush=True)
        for split in ("train", "validation", "test"):
            check(deadline)
            if task == "burn":
                path = root / "hl-v1/data" / f"burn_{split}.safetensors"
                expected = ready["burn"]["files"][split]
            else:
                manifest = old / f"{task}_{split}.json"
                if digest(manifest) != ready[task][split]["manifest"]:
                    raise ValueError("Changed Maps01 manifest")
                info = load(manifest)
                path = old / info["file"]
                expected = info["sha"]
            if digest(path) != expected:
                raise ValueError("Damaged " + path.name)
    rows = load(old / "drone_train.json")["rows"]
    manifest = bank / "tiles.json"
    if not manifest.exists():
        pack(local, bank, rows, deadline)
    parts = load(manifest)
    if [r[0] for part in parts for r in part["rows"]] != [r[0] for r in rows[::2]]:
        raise ValueError("Misaligned training tiles")
    for part in parts:
        if part["archive"] != SOURCE["train"][1] or digest(bank / part["file"]) != part["sha"]:
            raise ValueError("Invalid training tiles")
    write(
        bank / "ready.json", dict(source=source, original=ready, tiles=digest(manifest), parents=PARENTS)
    )
    print("Ready for Maps23", flush=True)


def overlay(bank, ready, data, deadline):
    from hashlib import sha256

    if digest(bank / "tiles.json") != ready["tiles"]:
        raise ValueError("Changed tile manifest")
    parts = load(bank / "tiles.json")
    x, rows = data
    replacements = [r for part in parts for r in part["rows"]]
    if [r[0] for r in rows[::2]] != [r[0] for r in replacements]:
        raise ValueError("Misaligned tiles")
    offset = 0
    for info in parts:
        checksum = sha256()
        end = offset + 2 * len(info["rows"])
        with (bank / info["file"]).open("rb") as f:
            for part in x[offset:end:2].split(32):
                check(deadline)
                buf = bytearray(part.numel())
                if f.readinto(buf) != len(buf):
                    raise EOFError("Truncated tiles")
                checksum.update(buf)
                part.copy_(torch.frombuffer(buf, dtype=torch.uint8).view(part.shape))
            if f.read(1) or checksum.hexdigest() != info["sha"]:
                raise ValueError("Damaged tiles")
        offset = end
    rows[::2] = replacements
