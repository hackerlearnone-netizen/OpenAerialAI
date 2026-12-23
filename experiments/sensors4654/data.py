"""Drive inputs are referenced in place and pinned to their digests."""

import io
from zipfile import ZipFile

import numpy as np
import torch
from frontier import data as old
from hl.checkpoint import check
from hl.data import load, write
from renew.data import PARTS, fetch
from safetensors.torch import load_file
from sensors3745 import read as original
from sensors3745.data import prior

from openaerialai.tracks.prepare import digest

from .models import LEGACY, SPECS


def previous(bank):
    return bank.parents[2] / "sensors3745-v1" / "37-38-39-40-41-42-43-44-45"


def read(bank, group, part):
    if part == "fresh":
        p = bank / f"{group}-fresh"
        d = load_file(str(p.with_suffix(".safetensors")))
        labels = (
            ["MU_18"] * len(d["x"])
            if group == "urban"
            else [r[0].split("/")[-1] for r in load(p.with_suffix(".json"))["source"]]
        )
        return d["x"], d["y"], labels
    if group == "hyper":
        p = prior(bank) / f"hyper-{part}"
        d = load_file(str(p.with_suffix(".safetensors")))
        return d["x"], d["y"], [load(p.with_suffix(".json"))["source"][0]] * len(d["x"])
    x, y, domains = original(previous(bank) / "data", group, part)
    if group == "forest":
        extra = load_file(str(bank / f"local-{part}.safetensors"))
        if not torch.equal(extra["y"], y):
            raise ValueError("LiDAR row mismatch")
        x = torch.cat([x, extra["x"]], 1)
    return x, y, domains


def lidar(bank, cache, deadline):
    import laspy
    from scipy.spatial import cKDTree

    with ZipFile(next(iter(old.files(cache, "forest", deadline).values()))) as z:
        for part, site in zip(PARTS, ["MID", "HIGH", "LOW"], strict=True):
            check(deadline)
            (name,) = [
                n
                for n in z.namelist()
                if n.startswith(site + "_")
                and "/plot_level/" in n
                and n.endswith("_ALS.las")
            ]
            pts = laspy.read(io.BytesIO(z.read(name)))
            xyz = pts.xyz
            tree = cKDTree(xyz[:, :2])
            features = []
            for i in range(0, len(xyz), 8192):
                check(deadline)
                a = xyz[i : i + 8192]
                dist, ids = tree.query(a[:, :2], k=48)
                dz = xyz[ids, 2] - a[:, 2, None]
                features.append(
                    np.column_stack(
                        [
                            v
                            for k in (8, 48)
                            for v in (
                                dist[:, k - 1],
                                dz[:, :k].mean(1),
                                dz[:, :k].std(1),
                            )
                        ]
                    )
                )
            valid = np.isin(pts.classification, [1, 2])
            old.save(
                bank,
                "local-" + part,
                np.concatenate(features)[valid],
                (pts.classification[valid] == 2).astype(np.int64),
                site,
            )


def land(bank, cache, deadline):
    tiles = old.TILES
    try:
        old.TILES = {"fresh": [(48, 16), (50, 14)]}
        old.world(bank, cache, deadline)
        if len(set(read(bank, "world", "fresh")[2])) != 2:
            raise ValueError("Missing region")
    finally:
        old.TILES = tiles


def flight(bank, cache, deadline):
    from renew2.data import write_split

    def archive(key, md5):
        return ZipFile(
            fetch(cache, "urban", key, deadline, record=10814413, expected=md5)
        )

    with (
        archive("MU_18.zip", "8960962bfc81dfeb651db42bf58fd6ee") as z,
        archive("MU_18_masks.zip", "d4c4f1c2099ecde9f959ae8cb6709a13") as m,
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
            for i in (550, 1950):
                for j in (250, 1600, 2900):
                    xs.append(x[i : i + 512, j : j + 512].transpose(2, 0, 1).copy())
                    ys.append(y[i : i + 512, j : j + 512].astype(np.uint8))
                    rows.append({"frame": name, "xy": [j, i]})
        write_split(
            bank,
            "urban",
            "fresh",
            {"x": torch.from_numpy(np.stack(xs)), "y": torch.from_numpy(np.stack(ys))},
            rows,
        )


def prepare(bank, source, deadline, tasks):
    from torchvision.models import ResNet18_Weights

    base = bank.parents[2]
    cache = bank / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    assets = {}

    def pin(p, sha):
        check(deadline)
        if digest(p) != sha:
            raise ValueError("Modified input " + str(p))
        assets[str(p.relative_to(base))] = sha

    prev = previous(bank)
    for key, sha in load(prev / "data/ready.json")["assets"].items():
        pin(base / key, sha)
    for key, sha in load(prior(bank) / "ready.json")["assets"].items():
        if key.startswith("hyper-"):
            pin(prior(bank) / key, sha)
    if load(prev / "data/classes.json")["labels"] != [
        "Ceramic",
        "Metal",
        "Mineral",
        "Plastic",
        "Vegetation",
    ]:
        raise ValueError("Unexpected vocabulary")
    for task, key in LEGACY.values():
        folder = prior(bank).parent / "runs" / str(task) / key
        pin(folder / "best.safetensors", load(folder / "fit.json")["sha"])
    for name in SPECS:
        folder = prev / "runs" / name
        pin(folder / "best.safetensors", load(folder / "fit.json")["sha"])

    def imagenet(bank, cache, deadline):
        torch.hub.download_url_to_file(
            ResNet18_Weights.IMAGENET1K_V1.url,
            str(bank / "encoder.pth"),
            hash_prefix="f37072fd",
        )

    for fn, files in [
        (imagenet, ["encoder.pth"]),
        (lidar, ["local-" + p + ".safetensors" for p in PARTS]),
        (flight, ["urban-fresh.json", "urban-fresh.safetensors"]),
        (land, ["world-fresh.json", "world-fresh.safetensors"]),
    ]:
        marker = bank / (fn.__name__ + ".done.json")
        if not marker.exists():
            print("Preparing", fn.__name__, flush=True)
            fn(bank, cache, deadline)
            write(
                marker,
                {"source": source, "files": {f: digest(bank / f) for f in files}},
            )
        state = load(marker)
        if state["source"] != source:
            raise ValueError("Changed source")
        for f in files:
            pin(bank / f, state["files"][f])
    write(
        bank / "ready.json",
        {"private": True, "assets": assets, "tasks": tasks, "source": source},
    )
    print("Ready. Keep all three Drive folders private.", flush=True)
