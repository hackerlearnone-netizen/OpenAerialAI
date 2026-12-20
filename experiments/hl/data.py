"""CPU-only staging. All remote artifacts are revision and digest pinned."""

from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import torch
from dg.data import load, verify
from PIL import Image

from openaerialai.adaptation.cache import _fetch
from openaerialai.environment_gpu import _deadline_guard
from openaerialai.environment_gpu import _write_json_atomic as write
from openaerialai.landcover_suite import EXPERTS
from openaerialai.tracks.prepare import _publish, _save, digest
from openaerialai_studies.large import BASE, SHA
from openaerialai_studies.public import SPLITS, validate

WEIGHTS = {
    "base": (
        "facebook/dinov2-base",
        "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
        "model.safetensors",
        "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
    ),
    "large": (
        "facebook/dinov2-large",
        "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
        "model.safetensors",
        "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23",
    ),
    "remote": (
        "chendelong/RemoteCLIP",
        "bf1d8a3ccf2ddbf7c875705e46373bfe542bce38",
        "RemoteCLIP-ViT-B-32.pt",
        "60014e395d930a3f2963d1d89c8522bf4ad56775571e4356e866864789af85c4",
    ),
    "geo": (
        "Zilun/GeoRSCLIP",
        "4920188e6eba4e711ef9848cfd7cb77e874ee33f",
        "ckpt/RS5M_ViT-B-32.pt",
        "129bafaa6a097b8be52e2babf27d24f0a934dae919201e538dc698611bd1ea01",
    ),
}
AID = "https://huggingface.co/datasets/isaaccorley/aid/resolve/e6767964e40f567a18eac6e6ca5fce397e4ce411/"
SOURCES = {
    "aid": (AID + "AID.zip", "79345ef1766e85f7b92cf556c809c4f32ff24228ae71aadf96780f74f48c26a4"),
    "land": (
        "https://huggingface.co/datasets/isaaccorley/landcoverai/resolve/5cdf9299bd6c1232506cf79373df01f6e6596b50/landcoverai100.zip",
        "bfe5bcf501a54cfd8ebf985346da50be5e8b751d3491812cd0c226b5a3abff41",
    ),
    "benv2": (
        "https://huggingface.co/datasets/aialliance/benv2/resolve/20ac91314d2959d585faef744e07a2beb219759d/geobench_benv2.tortilla",
        "821c2f429c3e85c158c758bbb215bf61170a2451a11284efaf0f89cef97e468a",
    ),
    "burn": (
        "https://huggingface.co/datasets/aialliance/burn_scars/resolve/a31f44bd17e4889c33777576068a14461c9e436a/geobench_burn_scars.tortilla",
        "9f865e72bc4aeb657ee03be167a093f80ee92403ccb2c23b4d19be1189e442aa",
    ),
}
AID_HASHES = [
    "807a725d2c07c77c0fd3014b341825f76aacfb47bd90485f8c222502945d4149",
    "b1bdacc9f5a406715b2b1e40648e5d4bc8929cadde4646c2fc5b2e3b6a3ead21",
    "84b08edcfd4d34bc62340ff0aebc0e07426865323bfd6c38868dc2bc8c70111b",
]
BEN = [
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
]
LAND = ["background", "building", "woodland", "water", "road"]


def fetch(url, path, sha, deadline):
    for attempt in range(3):
        try:
            path.with_suffix(".part").unlink(missing_ok=True)
            _fetch(url, path, 11 * 1024**3, sha, deadline)
            return
        except OSError:
            _deadline_guard(deadline)
            if attempt == 2:
                raise


def rgb(im):
    im = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    return (
        torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
        .reshape(224, 224, 3)
        .permute(2, 0, 1)
    )


def aerial(name, path, bank, deadline):
    land = name == "land"
    groups = {}
    with ZipFile(path) as z:
        for k, p, h in zip(SPLITS, ("train", "val", "test"), AID_HASHES, strict=True):
            if land:
                groups[k] = z.read(p + ".txt").decode().splitlines()
            else:
                f = path.parent / (p + ".txt")
                fetch(AID + "aid-" + p + ".txt", f, h, deadline)
                groups[k] = [s.lower() for s in f.read_text().splitlines()]
        keys = validate(groups, (70, 15, 15) if land else (6000, 2000, 2000))
        files = {}
        for i in z.infolist():
            key = PurePosixPath(i.filename).name.lower()
            if key in keys:
                if key in files or i.file_size > 8 * 1024**2:
                    raise ValueError("Invalid AID archive.")
                files[key] = i
        labels = LAND if land else sorted({key.rsplit("_", 1)[0] for key in keys})
        if not land and (len(labels) != 30 or set(files) != keys):
            raise ValueError("AID membership mismatch.")
        info = dict(labels=labels, files={}, counts=[])
        for k, names in groups.items():
            x = torch.empty(len(names), 3, 224, 224, dtype=torch.uint8)
            y = []
            for j, key in enumerate(names):
                _deadline_guard(deadline)
                with Image.open(BytesIO(z.read("output/" + key + ".jpg" if land else files[key]))) as im:
                    x[j] = rgb(im)
                    if land:
                        with Image.open(BytesIO(z.read("output/" + key + "_m.png"))) as mask:
                            if im.size != mask.size:
                                raise ValueError("Unaligned mask.")
                            m = mask.convert("L").resize((224, 224), Image.Resampling.NEAREST)
                            if m.getextrema()[1] >= 5:
                                raise ValueError("Invalid mask IDs.")
                            y.append(
                                torch.frombuffer(bytearray(m.tobytes()), dtype=torch.uint8).reshape(
                                    224, 224
                                )
                            )
                    else:
                        y.append(labels.index(key.rsplit("_", 1)[0]))
            info["files"][k] = _save(
                bank, name + "_" + k, x, torch.stack(y) if land else torch.tensor(y)
            )
            info["counts"].append(len(y))
    return info


def index(f):
    import pyarrow.parquet as pq

    f.seek(0)
    header = f.read(18)
    start = int.from_bytes(header[2:10], "little")
    length = int.from_bytes(header[10:18], "little")
    if header[:2] != b"#y" or not 0 < length < 256 * 1024**2:
        raise ValueError("Invalid tortilla index.")
    f.seek(start)
    return pq.ParquetFile(BytesIO(f.read(length))).read().to_pylist()


def chunk(f, row):
    size = row["tortilla:length"]
    if not 0 < size < 32 * 1024**2:
        raise ValueError("Invalid scene size.")
    f.seek(row["tortilla:offset"])
    return BytesIO(f.read(size))


def raster(f, row):
    from rasterio.io import MemoryFile

    with MemoryFile(chunk(f, row).read()) as m, m.open() as ds:
        return torch.from_numpy(ds.read(out_dtype="float32"))


def geobench(name, path, bank, deadline):
    ben = name == "benv2"
    info = dict(labels=BEN if ben else ["unburned", "burned"], files={}, counts=[])
    with path.open("rb") as f:
        rows = index(f)
        if len({r["tortilla:id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate ID.")
        for split in SPLITS:
            selected = [r for r in rows if r["tortilla:data_split"] == split]
            count = len(selected)
            if ben and split == "test":
                from datetime import datetime, timezone

                info["country"] = [str(r.get("country") or "unknown") for r in selected]
                info["season"] = [
                    ("DJF", "MAM", "JJA", "SON")[
                        (datetime.fromtimestamp(float(r["stac:time_start"]), timezone.utc).month % 12)
                        // 3
                    ]
                    if r.get("stac:time_start")
                    else "unknown"
                    for r in selected
                ]
            if not count:
                raise ValueError("Empty GEO-Bench split.")
            x = torch.empty(
                (count, 3, 120, 120) if ben else (count, 6, 224, 224),
                dtype=torch.uint8 if ben else torch.float16,
            )
            y = torch.zeros((count, 19) if ben else (count, 224, 224), dtype=torch.uint8)
            for i, row in enumerate(selected):
                _deadline_guard(deadline)
                sample = chunk(f, row)
                a, b = index(sample)
                if ben:
                    z = raster(sample, b)
                    if z.shape != (12, 120, 120):
                        raise ValueError("Wrong Sentinel-2 stack.")
                    x[i] = (z[[3, 2, 1]] * (255 / 3000)).clamp(0, 255).byte()
                    for label in row["labels"]:
                        y[i, BEN.index(label)] = 1
                else:
                    image, mask = raster(sample, a), raster(sample, b)
                    if (
                        image.shape != (6, 512, 512)
                        or mask.shape != (1, 512, 512)
                        or a["stac:geotransform"] != b["stac:geotransform"]
                        or a["stac:crs"] != b["stac:crs"]
                    ):
                        raise ValueError("Unaligned burn mask.")
                    mask = torch.where((mask == -1) | (mask == 255), 255, mask)
                    if not ((mask == 0) | (mask == 1) | (mask == 255)).all():
                        raise ValueError("Unexpected burn class.")
                    x[i] = torch.nn.functional.interpolate(
                        image.nan_to_num().clamp(-1, 2)[None], 224, mode="bilinear", align_corners=False
                    )[0]
                    y[i] = torch.nn.functional.interpolate(mask[None], 224, mode="nearest")[0, 0].byte()
            info["files"][split] = _save(bank, name + "_" + split, x, y)
            info["counts"].append(count)
            del x, y
            print(name, split, count, flush=True)
    return info


def prepare(root, local, deadline):
    from .models import vision

    torch.set_num_threads(2)
    bank = root / "hl-v1" / "data"
    bank.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True)
    old = root / "dg-v1" / "data"
    ready = {k: verify(old, k) for k in ("ms", "resisc45")}
    if digest(root / "studies-v2" / "weights" / BASE) != SHA:
        raise ValueError("Restore TerraMind Base.")
    EXPERTS["dino"]._weight_identity(root / "cache" / "dino", deadline)
    for key, (repo, rev, file, sha) in WEIGHTS.items():
        dest = bank / key
        dest.mkdir(exist_ok=True)
        path = dest / PurePosixPath(file).name
        if not path.exists():
            fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{file}", local / key, sha, deadline)
            _publish(local / key, path)
        if digest(path) != sha:
            raise ValueError("Invalid encoder " + key)
        with torch.no_grad():
            encoder, width = vision(key, dest, "cpu", deadline)
            if encoder(torch.zeros(1, 3, 224, 224, dtype=torch.uint8)).shape != (1, width):
                raise ValueError("Wrong encoder shape.")
            del encoder
        print("Checked", key, flush=True)
    for key, (url, sha) in SOURCES.items():
        manifest = bank / (key + ".json")
        if not manifest.exists():
            path = local / key
            print("Fetching", key, flush=True)
            fetch(url, path, sha, deadline)
            info = (aerial if key in ("land", "aid") else geobench)(key, path, bank, deadline)
            write(manifest, dict(info, source=sha))
        info = load(manifest)
        if info["source"] != sha or any(
            digest(bank / f"{key}_{k}.safetensors") != info["files"][k] for k in SPLITS
        ):
            raise ValueError("Invalid cache " + key)
        ready[key] = info
    write(bank / "ready.json", ready)
    print("Ready for H through L", flush=True)
