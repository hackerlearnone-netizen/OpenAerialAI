"""Pin the public panels and stage only the requested data and encoder weights."""

from hashlib import file_digest, md5
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import torch
from arena.weights import TIMM
from dg.data import CLASSES, PARQUET, RESISC, resisc, verify
from hl.checkpoint import check
from hl.data import (
    AID_HASHES,
    SOURCES,
    WEIGHTS,
    aerial,
    chunk,
    fetch,
    index,
    load,
    raster,
    write,
)
from PIL import Image
from torch.nn import functional as F

from openaerialai import environment_gpu_plan as rgb
from openaerialai import environment_spatial_plan as spatial
from openaerialai.landcover_data import EXTERNAL, LABELS
from openaerialai.tracks.prepare import PRITHVI, _publish, _save, digest, weight
from openaerialai_studies.public import PUBLIC, SPLITS, UC, validate

PANELS = {
    "eurosat": ("convnext_t", "lora", (16200, 5400, 5400)),
    "burn": ("prithvi_300", "full", (524, 160, 120)),
    "aid": ("large", "lora", (6000, 2000, 2000)),
    "ucmerced": ("large", "lora", (1260, 420, 420)),
    "resisc45": ("large", "lora", (18900, 6300, 6300)),
    "eurosat_spatial": ("convnext_t", "lora", (16200, 5400, 5400)),
}
RGB_ARCHIVES = dict(
    PUBLIC,
    eurosat_spatial=(
        spatial.SPLIT_SOURCE + "eurosat-spatial-",
        PANELS["eurosat_spatial"][2],
        tuple(spatial.SPLITS[part][1] for part in ("train", "val", "test")),
    ),
)


def fetch_cached(url, path, sha, deadline):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        fetch(url, path, sha, deadline)
    if len(sha) == 64:
        actual = digest(path)
    else:
        with path.open("rb") as stream:
            actual = file_digest(stream, lambda: md5(usedforsecurity=False)).hexdigest()
    if actual != sha:
        raise ValueError(f"Damaged download: {path}")
    return path


def stage_rgb(panel, folder, local, deadline):
    prefix, counts, hashes = RGB_ARCHIVES[panel]
    groups = {}
    for split, name, sha in zip(SPLITS, ("train", "val", "test"), hashes, strict=True):
        path = fetch_cached(
            prefix + name + ".txt", local / f"{panel}-{split}.txt", sha, deadline
        )
        groups[split] = path.read_text().splitlines()
    names = validate(groups, counts)
    aerial_scene = panel == "ucmerced"
    url, sha = (
        (UC + "UCMerced_LandUse.zip", EXTERNAL)
        if aerial_scene
        else (
            "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
            rgb.ARCHIVE_MD5,
        )
    )
    archive = fetch_cached(
        url, local / ("ucmerced.zip" if aerial_scene else "eurosat.zip"), sha, deadline
    )
    size = 224 if aerial_scene else 64
    with ZipFile(archive) as z:
        entries = {}
        for item in z.infolist():
            key = PurePosixPath(item.filename).name
            if key in names:
                if key in entries or item.file_size > 2**21:
                    raise ValueError("Duplicate or oversized RGB scene")
                entries[key] = item
        labels = sorted(
            {PurePosixPath(item.filename).parent.name for item in entries.values()}
        )
        if set(entries) != names or (
            len(labels) != 21 if aerial_scene else tuple(labels) != LABELS
        ):
            raise ValueError("RGB archive members differ from benchmark")
        files = {}
        for split, keys in groups.items():
            x = torch.empty(len(keys), 3, size, size, dtype=torch.uint8)
            y = []
            for row, key in enumerate(keys):
                check(deadline)
                item = entries[key]
                y.append(labels.index(PurePosixPath(item.filename).parent.name))
                with Image.open(BytesIO(z.read(item))) as image:
                    if min(image.size) < 64 or max(image.size) > 512:
                        raise ValueError("Unexpected RGB image dimensions")
                    data = image.convert("RGB").resize(
                        (size, size), Image.Resampling.BILINEAR
                    )
                    x[row] = (
                        torch.frombuffer(bytearray(data.tobytes()), dtype=torch.uint8)
                        .view(size, size, 3)
                        .permute(2, 0, 1)
                    )
            if set(y) != set(range(len(labels))):
                raise ValueError("Missing RGB class in split")
            files[split] = _save(folder, f"{panel}_{split}", x, torch.tensor(y))
    return {
        "labels": labels,
        "counts": counts,
        "manifests": list(hashes),
        "files": files,
    }


def stage_burn(archive, folder, deadline):
    counts = PANELS["burn"][2]
    files = {}
    with archive.open("rb") as stream:
        rows = index(stream)
        groups = {
            split: [row for row in rows if row["tortilla:data_split"] == split]
            for split in SPLITS
        }
        validate(
            {
                split: [row["tortilla:id"] for row in group]
                for split, group in groups.items()
            },
            counts,
        )
        for split, group in groups.items():
            size = 512 if split == "test" else 224
            x = torch.empty(len(group), 6, 224, 224, dtype=torch.float16)
            y = torch.empty(len(group), size, size, dtype=torch.uint8)
            for i, row in enumerate(group):
                check(deadline)
                sample = chunk(stream, row)
                raster_meta, mask_meta = index(sample)
                image, mask = raster(sample, raster_meta), raster(sample, mask_meta)
                if (
                    image.shape != (6, 512, 512)
                    or mask.shape != (1, 512, 512)
                    or any(
                        raster_meta[k] != mask_meta[k]
                        for k in ("stac:geotransform", "stac:crs")
                    )
                ):
                    raise ValueError("Unaligned Burn Scars tile")
                mask = mask.masked_fill((mask == -1) | (mask == 2), 255)
                if not ((mask == 0) | (mask == 1) | (mask == 255)).all():
                    raise ValueError("Unknown Burn Scars label")
                x[i] = F.interpolate(
                    image.nan_to_num().clamp(-1, 2)[None],
                    224,
                    mode="bilinear",
                    align_corners=False,
                )[0]
                y[i] = F.interpolate(mask[None], size, mode="nearest")[0, 0]
            files[split] = _save(folder, f"burn_{split}", x, y)
            print(f"Staged Burn Scars {split}: {len(group)}", flush=True)
    return {"labels": ["unburned", "burned"], "counts": counts, "files": files}


def base_path(root, key):
    if key == "prithvi_300":
        filename, sha = PRITHVI["large"][2:]
        return root / "studies-v2/weights" / filename, sha
    if key == "convnext_t":
        return root / "arena-v1/convnext_t.safetensors", TIMM[key][2]
    return root / "hl-v1/data/large/model.safetensors", WEIGHTS[key][3]


def stage_base(root, local, key, deadline):
    path, sha = base_path(root, key)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if key == "prithvi_300":
            weight(path.parent, local, "large", deadline)
        else:
            if key == "convnext_t":
                model, revision, _ = TIMM[key]
                repo, filename = "timm/" + model, "model.safetensors"
            else:
                repo, revision, filename, _ = WEIGHTS[key]
            src = fetch_cached(
                f"https://huggingface.co/{repo}/resolve/{revision}/{filename}",
                local / (key + "-base.safetensors"),
                sha,
                deadline,
            )
            _publish(src, path)
    if digest(path) != sha:
        raise ValueError(f"Damaged base weights: {path}")
    return sha


def data_folder(root, panel):
    name = "benchmarks" if panel in ("aid", "burn", "resisc45") else "studies-v2/public"
    return root / name


def source_identity(panel):
    if panel in RGB_ARCHIVES:
        prefix, _, hashes = RGB_ARCHIVES[panel]
        return {"prefix": prefix, "manifests": list(hashes)}
    if panel == "resisc45":
        return {"revision": RESISC, "hashes": [PARQUET[part][1] for part in SPLITS]}
    url, sha = SOURCES[panel]
    return {
        "url": url,
        "sha256": sha,
        **({"manifests": AID_HASHES} if panel == "aid" else {}),
    }


def prepare(root, local, panels, deadline):
    local.mkdir(parents=True, exist_ok=True)
    for panel in panels:
        key, _, counts = PANELS[panel]
        folder = data_folder(root, panel)
        folder.mkdir(parents=True, exist_ok=True)
        ready = folder / (panel + ".flagship.json")
        source = source_identity(panel)
        if ready.exists():
            info = load(ready)
        else:
            if panel in RGB_ARCHIVES:
                info = stage_rgb(panel, folder, local, deadline)
            elif panel == "resisc45":
                resisc(folder, local, deadline)
                info = verify(folder, panel)
                if info["labels"] != CLASSES:
                    raise ValueError("Unexpected RESISC labels")
            else:
                url, sha = SOURCES[panel]
                cache = root / "sources" / (panel + ".archive")
                if cache.exists():
                    archive = fetch_cached(url, cache, sha, deadline)
                else:
                    archive = fetch_cached(
                        url, local / (panel + ".archive"), sha, deadline
                    )
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    _publish(archive, cache)
                info = (
                    aerial(panel, archive, folder, deadline)
                    if panel == "aid"
                    else stage_burn(archive, folder, deadline)
                )
            info = dict(info, protocol=1, source=source, base=base_path(root, key)[1])
        if (info["protocol"], info["source"], tuple(info["counts"])) != (
            1,
            source,
            counts,
        ) or set(info["files"]) != set(SPLITS):
            raise ValueError(f"Unexpected split or source: {panel}")
        if info["base"] != stage_base(root, local, key, deadline):
            raise ValueError(f"Changed base: {panel}")
        for part, sha in info["files"].items():
            if digest(folder / f"{panel}_{part}.safetensors") != sha:
                raise ValueError(f"Damaged split: {panel}/{part}")
        write(ready, info)
        print(f"Ready: {panel} {counts}", flush=True)
