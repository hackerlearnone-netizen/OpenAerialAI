"""Prepare verified, immutable data on CPU. No model downloads in accelerator jobs."""

import shutil
from hashlib import sha256
from pathlib import PurePosixPath
from random import Random
from uuid import uuid4
from zipfile import ZipFile

import torch
from PIL import Image
from safetensors.torch import save_file, load_file

from ..adaptation.cache import _fetch, verify, HASHES
from ..environment_gpu import _deadline_guard, _write_json_atomic
from ..environment_spatial_data import read_spatial_manifests
from .. import environment_spatial_plan as spatial, environment_gpu_plan as rgb
from ..landcover_data import LABELS, SEED, MULTI, EXTERNAL, read_rgb, external_test, _rgb

PRITHVI = {
    "tiny": (
        "tiny-TL",
        "335eadc2c45ad5abe7bd307223e1c48c5b60c41b",
        "Prithvi_EO_V2_tiny_TL.pt",
        "d47326db9bad502b611f73e3e3f3a0e68b7b82640d67c22c795417f7209f8d70",
    ),
    "large": (
        "300M",
        "9eb1b1102806593963daa333bcc491b1c6f8562f",
        "Prithvi_EO_V2_300M.pt",
        "faab2c8b776f0723f93431747603a7ec586a54fc45473613b4322c29752486e7",
    ),
}


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        while block := stream.read(2**20):
            h.update(block)
    return h.hexdigest()


def _publish(origin, destination):
    temp = destination.with_name(uuid4().hex + ".pending")
    shutil.copyfile(origin, temp)
    temp.replace(destination)


def weight(root, local, kind, deadline):
    variant, revision, filename, checksum = PRITHVI[kind]
    dest = root / filename
    if not dest.exists():
        url = f"https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-{variant}/resolve/{revision}/{filename}"
        _fetch(url, local / filename, 1400 * 1024**2, checksum, deadline)
        _publish(local / filename, dest)
    if digest(dest) != checksum:
        raise ValueError("Unexpected Prithvi checkpoint.")
    return dest


def _extra(archive, regions, seen, expand, deadline):
    """Reserve 20 more test examples/class. Remaining train tiles only for track C."""
    out = {}
    with ZipFile(archive) as z:
        files = {PurePosixPath(f.filename).name: f for f in z.infolist() if f.filename.endswith(".jpg")}
        for part, region in [("fresh", "test"), ("extra", "train")]:
            if part == "extra" and not expand:
                continue
            rows = []
            for i, label in enumerate(LABELS):
                keys = sorted(k for k in regions[region] if k.startswith(label + "_"))
                Random(SEED + 700 + i).shuffle(keys)
                count = 0
                for key in keys:
                    _deadline_guard(deadline)
                    x, h = _rgb(z.read(files[key]), torch, Image)
                    if h in seen:
                        continue
                    seen.add(h)
                    rows.append((key, i, x))
                    count += 1
                    if part == "fresh" and count == 20:
                        break
                if part == "fresh" and count != 20:
                    raise ValueError(f"Fresh holdout needs 20 distinct remaining {label} scenes.")
            out[part] = (
                torch.stack([r[2] for r in rows]),
                torch.tensor([r[1] for r in rows]),
                [r[0] for r in rows],
            )
    return out


def _save(folder, part, x, y):
    path = folder / (part + ".safetensors")
    tmp = folder / (part + "-" + uuid4().hex + ".tmp")
    save_file({"x": x.contiguous(), "y": y.contiguous()}, str(tmp))
    tmp.replace(path)
    return digest(path)


def read(folder, name, checksum):
    file = folder / (name + ".safetensors")
    if digest(file) != checksum:
        raise ValueError(f"Cache mismatch: {name}")
    data = load_file(str(file))
    return data["x"], data["y"]


def _ms(path, names, splits, folder, deadline):
    from rasterio.io import MemoryFile

    hashes = {}
    seen = set()
    with ZipFile(path) as z:
        entries = {}
        for f in z.infolist():
            p = PurePosixPath(f.filename)
            if p.suffix.lower() != ".tif" or p.name.startswith("."):
                continue
            key = p.stem + ".jpg"
            if key in entries or f.file_size > 2**21:
                raise ValueError("Unexpected TIFF entry.")
            entries[key] = f
        for part, keys in names.items():
            tiles = torch.empty((len(keys), 13, 64, 64), dtype=torch.int16)
            for i, key in enumerate(keys):
                _deadline_guard(deadline)
                with MemoryFile(z.read(entries[key])) as mem, mem.open() as ds:
                    if (ds.count, ds.height, ds.width) != (13, 64, 64):
                        raise ValueError("Expected 13-band EuroSAT.")
                    tile = ds.read(out_dtype="int32")
                if tile.min() < 0 or tile.max() > 32767:
                    raise ValueError("Invalid spectral range.")
                h = sha256(tile.tobytes()).digest()
                if h in seen:
                    raise ValueError("Repeated spectral tile in selected splits.")
                seen.add(h)
                tiles[i].copy_(torch.from_numpy(tile))
            hashes[part] = _save(folder, "ms_" + part, tiles, splits[part][1])
            print("Paired", part, len(keys), flush=True)
    return hashes


def prepare(root, local, scope, deadline):
    if scope not in ("A", "B", "AB", "ABC", "C"):
        raise ValueError("Invalid scope.")
    local.mkdir(parents=True)
    bank = root / "tracks-v1" / "data"
    bank.mkdir(parents=True, exist_ok=True)
    archive = local / "EuroSAT_RGB.zip"
    _fetch(
        "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
        archive,
        rgb.MAX_ARCHIVE_BYTES,
        rgb.ARCHIVE_MD5,
        deadline,
    )
    for file, checksum, _ in spatial.SPLITS.values():
        _fetch(
            spatial.SPLIT_SOURCE + file,
            local / "lists" / file,
            spatial.MAX_MANIFEST_BYTES,
            checksum,
            deadline,
        )
    regions, _ = read_spatial_manifests(local / "lists", deadline)
    splits, names, seen = read_rgb(archive, regions, torch, Image, deadline)
    verify(splits)
    extra = _extra(archive, regions, seen, "C" in scope, deadline)
    for part, (x, y, keys) in extra.items():
        names[part], splits[part] = keys, (x, y)
    fresh = _save(bank, "fresh", *splits["fresh"])
    if "A" in scope:
        uc = local / "uc.zip"
        _fetch(
            "https://huggingface.co/datasets/torchgeo/ucmerced/resolve/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip",
            uc,
            600 * 1024**2,
            EXTERNAL,
            deadline,
        )
        external = _save(bank, "external", *external_test(uc, seen.copy(), torch, Image, deadline))
        _write_json_atomic(bank / "A.json", dict(fresh=fresh, external=external, hashes=HASHES))
    if "B" in scope or "C" in scope:
        from .spectral import smoke

        for track, kind in (("B", "tiny"), ("C", "large")):
            if track in scope:
                weight(bank, local, kind, deadline)
                smoke(root, bank, kind, deadline)
        ms = local / "EuroSAT_MS.zip"
        saved = bank / ms.name
        if saved.exists():
            shutil.copyfile(saved, ms)
        else:
            _fetch(
                "https://zenodo.org/records/7711810/files/EuroSAT_MS.zip?download=1",
                ms,
                2400 * 1024**2,
                MULTI,
                deadline,
            )
            _publish(ms, saved)
        from ..landcover_data import _verify

        _verify(ms, MULTI, deadline)
        hashes = _ms(ms, names, splits, bank, deadline)
        info = dict(fresh=fresh, ms=hashes, hashes=HASHES)
        if "B" in scope:
            _write_json_atomic(bank / "B.json", info)
        if "C" in scope:
            info["extra"] = _save(bank, "extra", *splits["extra"])
            _write_json_atomic(bank / "C.json", info)
    print("Preparation complete", scope, bank)
