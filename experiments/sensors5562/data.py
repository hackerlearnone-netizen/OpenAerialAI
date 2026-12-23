"""CPU-only preparation and private, manifest-checked input reuse."""

import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from frontier import data as old
from hl.checkpoint import check
from hl.data import load, write
from PIL import Image
from renew.data import PARTS, fetch
from safetensors.torch import load_file
from sensors4654 import data as previous
from sensors4654.train import best as old_best

from openaerialai.tracks.prepare import digest

from .models import MENUS, NEW

# Original 55–62 notebook. Only the flood conversion changed.
PRE_FLOOD_FIX = "0960b0c2ef44c0672d5776e27d0485a1f501c128f2c10c36f45959c8c47bd048"

TEST = ("brazil", "germany", "laos", "niger")
ADAPT = (
    "greece_thessaly/1",
    "greece_thessaly/2",
    "greece_thessaly/3",
    "greece_thessaly/4",
    "spain_extremadura/1",
    "spain_extremadura/2",
    "spain_extremadura/3",
)
CALIBRATION = (
    "italia_toscania/1",
    "italia_toscania/2",
    "italia_toscania/3",
    "italia_emilia_romagna/1",
    "italia_emilia_romagna/2",
)
TILES = {
    "expand": [(47, 19), (52, 4), (50, 20)],
    "locked": [(41, 12), (52, 21), (53, 9), (48, 7)],
}


def prior(bank):
    return bank.parents[2] / "sensors4654-v1" / "46-47-48-49-50-51-52-53-54"


def old_path(bank, n):
    root = prior(bank)
    return old_best(root / "data", root / "runs", n)


def patches(z, root, deadline):
    def array(name):
        return np.load(io.BytesIO(z.read(name)), allow_pickle=False)

    y = array(root + "/mask.npy").squeeze()
    if y.ndim != 2 or not np.isin(y, [0, 1]).all():
        raise ValueError(root)
    dates = sorted(
        p
        for p in z.namelist()
        if p.startswith(root + "/all_bands/") and p.endswith(".npy")
    )
    if len(dates) < 3:
        raise ValueError(root)
    frames = []
    valid = np.ones(y.shape, dtype=bool)
    for name in [dates[0], dates[-2], dates[-1]]:
        check(deadline)
        bands = array(name)
        if bands.shape != (*y.shape, 14):
            raise ValueError(name)
        valid &= bands[:, :, -1] == 0
        with Image.open(
            io.BytesIO(z.read(root + "/rgb/" + Path(name).stem + ".png"))
        ) as im:
            rgb = np.asarray(im.convert("RGB"))
        if rgb.shape[:2] != y.shape:
            raise ValueError(name)
        frames.append(rgb.transpose(2, 0, 1))
    x = np.concatenate(frames)
    y = np.where(valid, y, 255).astype(np.uint8)
    h, w = y.shape
    pad = ((0, -h % 128), (0, -w % 128))
    y = np.pad(y, pad, constant_values=255)
    x = np.pad(x, ((0, 0), *pad))
    for i in range(0, h, 128):
        for j in range(0, w, 128):
            mask = y[i : i + 128, j : j + 128]
            if (mask != 255).any():
                yield x[:, i : i + 128, j : j + 128], mask


def floods(bank, cache, deadline):
    archive = fetch(
        cache,
        "flood",
        "dataset.zip",
        deadline,
        record=14891438,
        expected="fb8ee048dca7617e03b159f764f487c4",
    )
    with ZipFile(archive) as z:
        for split, part, events in [
            ("train", "adapt", ADAPT),
            ("train", "calibration", CALIBRATION),
            ("test", "locked", TEST),
        ]:
            xs, ys, labels = [], [], []
            for event in events:
                for x, y in patches(z, "dataset/" + split + "/" + event, deadline):
                    xs.append(x)
                    ys.append(y)
                    labels.append(event)
                if event not in labels:
                    print("Skipping", part, event, "no common clear pixels", flush=True)
            if not xs:
                raise ValueError("No cloud-free pixels in flood split " + part)
            print("Flood windows", part, len(xs), sorted(set(labels)), flush=True)
            old.save(
                bank, "change-" + part, np.stack(xs).astype("float32") / 255, ys, labels
            )


def points(bank, cache, deadline):
    import laspy
    from scipy.spatial import cKDTree

    previous_cache = prior(bank) / "data/downloads"
    filename = "Bile_Labe_Valley.zip"
    location = (
        previous_cache
        if (previous_cache / filename).exists()
        and (previous_cache / (filename + ".json")).exists()
        else cache
    )
    if location == previous_cache:
        archive = location / filename
        if digest(archive) != load(location / (filename + ".json"))["sha256"]:
            raise ValueError("Modified ALS archive")
    else:
        archive = old.files(cache, "forest", deadline)[filename]
    with ZipFile(archive) as z:
        for part, site in zip(PARTS, ["MID", "HIGH", "LOW"], strict=True):
            (name,) = [
                n
                for n in z.namelist()
                if n.startswith(site + "_")
                and "/plot_level/" in n
                and n.endswith("_ALS.las")
            ]
            pts = laspy.read(io.BytesIO(z.read(name)))
            xyz = pts.xyz
            valid = np.isin(pts.classification, [1, 2])
            tree = cKDTree(xyz[:, :2])
            x = []
            centers = xyz[valid]
            for i in range(0, len(centers), 4096):
                check(deadline)
                a = centers[i : i + 4096]
                ids = tree.query(a[:, :2], k=32)[1]
                x.append((xyz[ids] - a[:, None]).reshape(len(a), 96))
            old.save(
                bank,
                "points-" + part,
                np.concatenate(x),
                (pts.classification[valid] == 2).astype(np.int64),
                site,
            )


def world(bank, cache, deadline):
    tiles = old.TILES
    try:
        old.TILES = TILES
        old.world(bank, cache, deadline)
        for key, regions in TILES.items():
            if len(set(read(bank, "world", key)[2])) != len(regions):
                raise ValueError("Missing ESA tile")
    finally:
        old.TILES = tiles


def backbones(bank, cache, deadline):
    from torchvision.models import Swin_T_Weights
    from torchvision.models.segmentation import FCN_ResNet50_Weights

    for name, w in [
        ("55-swin", Swin_T_Weights.IMAGENET1K_V1),
        ("55-fcn", FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1),
    ]:
        check(deadline)
        torch.hub.download_url_to_file(
            w.url,
            str(bank / (name + ".pth")),
            hash_prefix=Path(w.url).stem.split("-")[-1],
        )


def flight(bank, cache, deadline):
    from renew2.data import write_split

    def archive(key, md5):
        return ZipFile(
            fetch(cache, "urban", key, deadline, record=10814413, expected=md5)
        )

    with (
        archive("MU_09.zip", "67a7d4c5d1b72125f72e7772d3ef7f5e") as z,
        archive("MU_09_masks.zip", "12f8dffcdfe8a8e1ba3d5c4cb83bc493") as m,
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
            "locked",
            {"x": torch.from_numpy(np.stack(xs)), "y": torch.from_numpy(np.stack(ys))},
            rows,
        )


def prepare(bank, source, deadline, tasks):
    cache = bank / "downloads"
    cache.mkdir(exist_ok=True, parents=True)
    assets = {}

    def pin(p, sha):
        check(deadline)
        if digest(p) != sha:
            raise ValueError("Changed input " + str(p))
        assets[str(p.relative_to(bank.parents[2]))] = sha

    last = prior(bank)
    for key, sha in load(last / "data/ready.json")["assets"].items():
        pin(bank.parents[2] / key, sha)
    registry = load(last / "runs/router-v15.json")
    if registry["version"] != 15 or not registry["private"]:
        raise ValueError("Expected private V15")
    pin(last / "runs/router-v15.json", digest(last / "runs/router-v15.json"))
    for name in {n for names in MENUS.values() for n in names} - NEW | {"39-all"}:
        pin(old_path(bank, name), registry["sha"][name])
    for n in {n for r in registry["groups"].values() for n in r["members"]}:
        pin(old_path(bank, n), registry["sha"][n])
    jobs = [
        (backbones, ["55-swin.pth", "55-fcn.pth"]),
        (flight, ["urban-locked"]),
        (points, ["points-" + p for p in PARTS]),
        (world, ["world-expand", "world-locked"]),
        (floods, ["change-adapt", "change-calibration", "change-locked"]),
    ]
    for fn, stems in jobs:
        marker = bank / (fn.__name__ + ".done.json")
        files = (
            stems
            if fn == backbones
            else [s + ext for s in stems for ext in (".json", ".safetensors")]
        )
        if not marker.exists():
            print("Preparing", fn.__name__, flush=True)
            fn(bank, cache, deadline)
            write(
                marker,
                {"source": source, "files": {f: digest(bank / f) for f in files}},
            )
        state = load(marker)
        reused = state["source"] == PRE_FLOOD_FIX and fn in (backbones, flight, points, world)
        if state["source"] != source and not reused:
            raise ValueError("Changed code")
        for f in files:
            pin(bank / f, state["files"][f])
        if reused:
            print("Verified original", fn.__name__, flush=True)
    write(
        bank / "ready.json",
        {"source": source, "tasks": tasks, "private": True, "assets": assets},
    )
    print("Ready. Preserve the private Drive folders.", flush=True)


def read(bank, g, part):
    if part in ("expand", "locked", "calibration", "adapt"):
        p = bank / f"{g}-{part}"
        data = load_file(str(p.with_suffix(".safetensors")))
        domains = (
            ["MU_09"] * len(data["x"])
            if g == "urban"
            else load(p.with_suffix(".json"))["source"]
        )
        if g == "world":
            domains = [r[0].split("/")[-1] for r in domains]
        return data["x"], data["y"], domains
    x, y, domains = previous.read(prior(bank) / "data", g, part)
    if g == "forest":
        extra = load_file(str(bank / f"points-{part}.safetensors"))
        if not torch.equal(extra["y"], y):
            raise ValueError("Point alignment")
        x = torch.cat([x, extra["x"]], 1)
    return x, y, domains
