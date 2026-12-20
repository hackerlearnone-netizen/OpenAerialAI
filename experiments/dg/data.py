"""CPU staging for the sequential L4 queue."""

import json
import shutil
from io import BytesIO

import torch
from PIL import Image

from openaerialai.adaptation.cache import HASHES, _fetch
from openaerialai.environment_gpu import _deadline_guard, _write_json_atomic
from openaerialai.landcover_data import LABELS, MULTI, _verify
from openaerialai.landcover_suite import EXPERTS
from openaerialai.tracks.prepare import _ms, _save, digest, read
from openaerialai_studies.large import BASE, SHA
from openaerialai_studies.public import PUBLIC, SPLITS, prepare_public, validate

RESISC = "https://huggingface.co/datasets/timm/resisc45/resolve/fe12fc5f1b7606543b0355eda392f1ddc54625c6/data/"
PARQUET = {
    "train": (18900, "e770542a7a1e0cef03a6e8d8b8157d13e183f3fc769fb90644fd55997fdb9d81"),
    "validation": (6300, "9b77fdee21dc3d481941f4f2503ae2b328efdf3389a2189c104023e47dada455"),
    "test": (6300, "55b3bd4bb0005b31a95d53a378a5a371ad4669768fca70502aa5d6d518fe80fe"),
}
CLASSES = "airplane airport baseball_diamond basketball_court beach bridge chaparral church circular_farmland cloud commercial_area dense_residential desert forest freeway golf_course ground_track_field harbor industrial_area intersection island lake meadow medium_residential mobile_home_park mountain overpass palace parking_lot railway railway_station rectangular_farmland river roundabout runway sea_ice ship snowberg sparse_residential stadium storage_tank tennis_court terrace thermal_power_station wetland".split()


def load(path):
    return json.loads(path.read_text())


def decode(path, count, seen, deadline):
    import pyarrow.parquet as pq

    x = torch.empty(count, 3, 224, 224, dtype=torch.uint8)
    y = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            _deadline_guard(deadline)
            key = row["image_id"]
            if not key or key in seen or not 0 <= row["label"] < len(CLASSES) or len(y) >= count:
                raise ValueError("Invalid or repeated RESISC scene.")
            seen.add(key)
            with Image.open(BytesIO(row["image"]["bytes"])) as im:
                if im.size != (256, 256):
                    raise ValueError("Unexpected RESISC resolution.")
                tile = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                x[len(y)].copy_(
                    torch.frombuffer(bytearray(tile.tobytes()), dtype=torch.uint8)
                    .reshape(224, 224, 3)
                    .permute(2, 0, 1)
                )
            y.append(row["label"])
    if len(y) != count or set(y) != set(range(len(CLASSES))):
        raise ValueError("Incomplete RESISC partition.")
    return x, torch.tensor(y)


def resisc(bank, local, deadline):
    seen = set()
    info = dict(labels=CLASSES, files={}, counts=[], revision=RESISC)
    for part, (count, sha) in PARQUET.items():
        file = local / (part + ".parquet")
        _fetch(RESISC + part + "-00000-of-00001.parquet", file, 300 * 1024**2, sha, deadline)
        x, y = decode(file, count, seen, deadline)
        info["files"][part] = _save(bank, "resisc45_" + part, x, y)
        info["counts"].append(count)
        print("Prepared RESISC", part, len(y), flush=True)
        del x, y
    _write_json_atomic(bank / "resisc45.json", info)


def spectral(root, bank, local, deadline):
    prefix, counts, hashes = PUBLIC["eurosat"]
    groups = {}
    for part, file_id, sha in zip(SPLITS, ("train", "val", "test"), hashes, strict=True):
        file = local / (part + ".txt")
        _fetch(prefix + file_id + ".txt", file, 512 * 1024, sha, deadline)
        groups[part] = file.read_text().splitlines()
    validate(groups, counts)
    info = load(bank / "eurosat.json")
    splits = {}
    for part, names in groups.items():
        _, y = read(bank, "eurosat_" + part, info["files"][part])
        if [LABELS[i] for i in y.tolist()] != [key.split("_")[0] for key in names]:
            raise ValueError("RGB/MS ordering mismatch.")
        splits[part] = (None, y)
    file = local / "EuroSAT_MS.zip"
    old = root / "tracks-v1" / "data" / file.name
    if old.exists():
        shutil.copyfile(old, file)
        _verify(file, MULTI, deadline)
    else:
        _fetch(
            "https://zenodo.org/records/7711810/files/EuroSAT_MS.zip?download=1",
            file,
            2400 * 1024**2,
            MULTI,
            deadline,
        )
    files = _ms(file, groups, splits, bank, deadline)
    _write_json_atomic(bank / "ms.json", dict(info, files=files))


def verify(bank, name):
    info = load(bank / (name + ".json"))
    if name == "resisc45":
        if info["revision"] != RESISC or info["labels"] != CLASSES:
            raise ValueError("Unexpected RESISC revision.")
    else:
        key = "eurosat" if name == "ms" else name
        if info["manifests"] != list(PUBLIC[key][2]):
            raise ValueError("Changed public partition.")
    for part in SPLITS:
        if digest(bank / f"{name}_{part}.safetensors") != info["files"][part]:
            raise ValueError("Damaged cache for " + name)
    return info


def prepare(root, local, deadline):
    bank = root / "dg-v1" / "data"
    bank.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True)
    if digest(root / "studies-v2" / "weights" / BASE) != SHA:
        raise ValueError("Restore the screen weights.")
    for key in ("dino", "mobile", "terra"):
        EXPERTS[key]._weight_identity(root / "cache" / key, deadline)
    track = root / "tracks-v1" / "data"
    prior = load(track / "B.json")
    if prior["hashes"] != HASHES:
        raise ValueError("Unexpected spatial dataset.")
    spatial_files = {"ms_" + k: h for k, h in prior["ms"].items()}
    spatial_files["fresh"] = prior["fresh"]
    for path, h in spatial_files.items():
        if digest(track / (path + ".safetensors")) != h:
            raise ValueError("Restore original Track B data.")
    if not all((bank / (n + ".json")).exists() for n in PUBLIC):
        old = root / "studies-v2" / "public"
        if not all((old / (n + ".json")).exists() for n in PUBLIC):
            prepare_public(local, local, deadline)
            old = local / "studies-v2" / "public"
        for n in PUBLIC:
            verify(old, n)
            for k in SPLITS:
                file = old / f"{n}_{k}.safetensors"
                shutil.copyfile(file, bank / file.name)
            _write_json_atomic(bank / (n + ".json"), load(old / (n + ".json")))
    ready = {n: verify(bank, n) for n in PUBLIC}
    for name, action in (
        ("ms", lambda: spectral(root, bank, local, deadline)),
        ("resisc45", lambda: resisc(bank, local, deadline)),
    ):
        if not (bank / (name + ".json")).exists():
            action()
        ready[name] = verify(bank, name)
    ready["spatial"] = prior
    _write_json_atomic(bank / "ready.json", ready)
    print("Ready for D through G", flush=True)
