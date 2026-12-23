"""Reuse completed Colab tensors by digest. Keep extra benchmarks isolated."""

import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from frontier import data as frontier_data
from hl.checkpoint import check
from hl.data import load, write
from renew.data import PARTS, fetch
from renew2.data import FRAME_COUNTS, write_split

from openaerialai.tracks.prepare import digest

from .models import SPECS


def prior(bank):
    return (
        bank.parents[2] / "sensors2836-v1" / "-".join(map(str, range(28, 37))) / "data"
    )


def external_world(bank, cache, deadline):
    # Single-process preparation. Scope the replacement to this conversion so
    # the archived Sensors28–36 exporter and its notebook hashes stay intact.
    original = frontier_data.TILES
    try:
        frontier_data.TILES = {"external": [(47, 8), (51, 7)]}
        frontier_data.world(bank, cache, deadline)
    finally:
        frontier_data.TILES = original


def external_urban(bank, cache, deadline):
    def archive(key, md5):
        return ZipFile(
            fetch(cache, "urban", key, deadline, record=10814413, expected=md5)
        )

    with (
        archive("KA_01.zip", "45c87574fc8e672750b888fbcac51a47") as z,
        archive("KA_01_masks.zip", "7949e5a04ee2e1be080bb270bdd598fb") as m,
    ):
        xs, ys, rows = [], [], []
        for name in sorted(
            n for n in z.namelist() if n.startswith("images/") and n.endswith(".npy")
        ):
            check(deadline)
            x = np.load(io.BytesIO(z.read(name)), allow_pickle=False)
            y = np.load(
                io.BytesIO(m.read(name.replace("images/", "masks/", 1))),
                allow_pickle=False,
            )
            if (
                x.shape != (3000, 3750, 4)
                or x.dtype != np.uint8
                or y.shape != x.shape[:2]
                or y.min() < 0
                or y.max() > 9
            ):
                raise ValueError(name)
            for top in (550, 1950):
                for left in (250, 1600, 2900):
                    xs.append(
                        x[top : top + 512, left : left + 512].transpose(2, 0, 1).copy()
                    )
                    ys.append(y[top : top + 512, left : left + 512].astype(np.uint8))
                    rows.append({"frame": name, "xy": [left, top]})
        write_split(
            bank,
            "urban",
            "external",
            {"x": torch.from_numpy(np.stack(xs)), "y": torch.from_numpy(np.stack(ys))},
            rows,
        )


def paths_for(bank, group, part):
    base = bank if part == "external" or group == "spectra" else prior(bank)
    stem = base / f"{group}-{part}"
    meta = load(stem.with_suffix(".json"))
    if group == "urban":
        # The original exporter appends six windows per frame in flight order.
        flights = {
            "train": ("MU_01", "MU_15", "MU_42"),
            "validation": ("MU_02", "MU_43"),
            "test": ("KA_02", "MU_16"),
        }
        domains = (
            ["KA_01"] * len(meta["rows"])
            if part == "external"
            else [
                flight
                for flight in flights[part]
                for _ in range(6 * FRAME_COUNTS[flight])
            ]
        )
        if len(domains) != len(meta["rows"]):
            raise ValueError("Unexpected flight layout")
    else:
        raw = meta["source"]
        if group == "world":
            domains = [r[0].split("/")[-1] for r in raw]
        elif group == "change":
            domains = [Path(r[0][0]).parts[-3] for r in raw]
        elif group == "forest":
            domains = [raw] * meta["shape"][0]
        else:
            domains = raw
    return stem.with_suffix(".safetensors"), domains


def prepare(bank, source, deadline, tasks):
    from .spectral import spectra

    base = prior(bank)
    groups = sorted({v[0] for name, v in SPECS.items() if int(name[:2]) in tasks})
    cache = bank / "downloads"
    cache.mkdir(exist_ok=True, parents=True)
    assets = {}
    if any(g != "spectra" for g in groups):
        if not (base / "ready.json").is_file():
            raise ValueError(f"Missing original Sensors28-36 data at {base}")
        expected = load(base / "ready.json")["assets"]
        for group in groups:
            if group == "spectra":
                continue
            for part in PARTS:
                for ext in ["json", "safetensors"]:
                    check(deadline)
                    key = f"{group}-{part}.{ext}"
                    if digest(base / key) != expected[key]:
                        raise ValueError("Changed prior data " + key)
                    assets[str((base / key).relative_to(bank.parents[2]))] = expected[
                        key
                    ]
    tasks_to_stage = []
    if "spectra" in groups:
        tasks_to_stage.append(("spectra", spectra))
    if 45 in tasks:
        if "urban" in groups:
            tasks_to_stage.append(("urban", external_urban))
        if "world" in groups:
            tasks_to_stage.append(("world", external_world))
    for group, fn in tasks_to_stage:
        marker = bank / (group + ".done.json")
        if not marker.exists():
            fn(bank, cache, deadline)
            files = [
                f"{group}-{part}.{ext}"
                for part in (PARTS if group == "spectra" else ["external"])
                for ext in ("json", "safetensors")
            ]
            if group == "spectra":
                files.append("classes.json")
            write(
                marker,
                {"source": source, "files": {key: digest(bank / key) for key in files}},
            )
        state = load(marker)
        if state["source"] != source:
            raise ValueError("Mismatched preparation")
        for key, sha in state["files"].items():
            if digest(bank / key) != sha:
                raise ValueError("Changed input " + key)
            assets[str((bank / key).relative_to(bank.parents[2]))] = sha
    write(
        bank / "ready.json",
        {"source": source, "tasks": tasks, "assets": assets, "private": True},
    )
    print("Ready. Keep the original and new private folders.", flush=True)
