"""Recheck private tensors and select extra training rows without touching test labels."""

from random import Random

import torch
from hl.checkpoint import check
from hl.data import load, write
from maps.models import build
from safetensors.torch import load_file

from openaerialai.tracks.prepare import digest, read

PARENTS = {
    "drone": "219553b79a5bb6ed42bf8a9a5dd81fad59de6cc971e37862d86629279cb0e562",
    "land": "3e02753e34a4e0c011755bd7fa0dcb4e0f94775470da2627e1b4eae4905bfdb7",
}


def parent(bank, task):
    path = bank.parents[1] / "maps23-v1/runs/maps23" / task / "best.safetensors"
    if digest(path) != PARENTS[task]:
        raise ValueError("Changed Maps23 checkpoint for " + task)
    model = build(task, bank)
    model.load_state_dict(load_file(str(path)), strict=True)
    return model


def focus(rows, roads):
    # One extra presentation per selected source row at most.
    rng = Random(20261224)
    trucks = []
    small = []
    for i, (_, boxes, _) in enumerate(rows):
        if any(c == 6 for c, *_ in boxes):
            trucks.append(i)
        elif any(0 < (r - l) * (b - t) < 32**2 for c, l, t, r, b in boxes):
            small.append(i)
    rng.shuffle(trucks)
    rng.shuffle(small)
    road_ids = [i for i, n in enumerate(roads) if n > 0]
    rng.shuffle(road_ids)
    if not trucks or not small or not road_ids:
        raise ValueError("No training examples for a focus group")
    cap = max(1, len(rows) // 10)
    return dict(trucks=trucks[:cap], small=small[:cap], roads=road_ids[: max(1, len(roads) // 5)])


def verify_file(path, sha, dest):
    # Reuse completed CPU checks on retry. GPU loading always hashes the full input.
    marker = dest / (path.name + ".checked.json")
    stat = path.stat()
    stamp = dict(sha=sha, size=stat.st_size, modified=stat.st_mtime_ns)
    if marker.exists() and load(marker) == stamp:
        return
    if digest(path) != sha:
        raise ValueError("Changed tensor or crop " + path.name)
    write(marker, stamp)


def prepare(root, local, deadline, source):
    if torch.cuda.is_available():
        raise RuntimeError("Select CPU")
    torch.set_num_threads(2)
    bank = root / "maps-v1/data"
    previous = root / "maps23-v1/data"
    run = root / "maps23-v1/runs/maps23"
    dest = root / "maps04-v1/data"
    dest.mkdir(parents=True, exist_ok=True)
    ready = load(previous / "ready.json")
    baseline = load(run / "summary.json")
    if load(run / "identity.json")["ready"] != ready or load(bank / "ready.json") != ready["original"]:
        raise ValueError("Changed Maps23 inputs")
    for task, sha in PARENTS.items():
        check(deadline)
        if baseline[task]["fit"]["sha"] != sha:
            raise ValueError("Use original Maps23 run")
        model = parent(bank, task)
        with torch.no_grad():
            model(torch.zeros(1, 3, 128, 128))
        del model
        print("Restored Maps23", task, flush=True)
        for split in ("train", "validation", "test"):
            check(deadline)
            manifest = bank / f"{task}_{split}.json"
            if digest(manifest) != ready["original"][task][split]["manifest"]:
                raise ValueError("Changed split " + str(manifest))
            info = load(manifest)
            if task == "land" and split == "train":
                images, masks = read(bank, "land_train", info["sha"])
                del images
                roads = []
                for m in masks.split(64):
                    check(deadline)
                    roads.extend((m == 4).sum((1, 2)).tolist())
                del masks
            else:
                verify_file(bank / info["file"], info["sha"], dest)
            if task == "drone" and split == "train":
                rows = info["rows"]
            print("Verified", task, split, flush=True)
    manifest = previous / "tiles.json"
    if digest(manifest) != ready["tiles"]:
        raise ValueError("Changed Maps23 tiles")
    tiles = []
    for part in load(manifest):
        check(deadline)
        verify_file(previous / part["file"], part["sha"], dest)
        tiles.extend(part["rows"])
    if [r[0] for r in tiles] != [r[0] for r in rows[::2]]:
        raise ValueError("Misaligned crops")
    rows[::2] = tiles
    extra = focus(rows, roads)
    print("Additional training rows", {k: len(v) for k, v in extra.items()}, flush=True)
    write(
        dest / "ready.json",
        dict(
            source=source,
            original=ready["original"],
            tiles=ready["tiles"],
            parents=PARENTS,
            extra=extra,
            baseline=digest(run / "summary.json"),
        ),
    )
    print("Ready for Maps04", flush=True)
