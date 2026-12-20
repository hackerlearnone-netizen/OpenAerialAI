"""Fixed scene-level dataset readers for the separately approved land-cover suite."""
from hashlib import sha256, md5
from io import BytesIO
from pathlib import PurePosixPath
from random import Random
from zipfile import ZipFile

from .environment_gpu import _deadline_guard
from .environment_spatial_data import MANIFEST_LABELS

LABELS = tuple(sorted(MANIFEST_LABELS))
SEED = 20261222
COUNTS = {"train": 250, "validation": 36, "calibration": 34, "policy": 34, "test": 90}
REGIONS = {"train": ("train",), "val": ("validation", "calibration", "policy"), "test": ("test",)}
EXTERNAL = "06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb"
MULTI = "091174add3c8e680a49244acf185b9f0"


def _verify(path, expected, deadline):
    digest = sha256() if expected == EXTERNAL else md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while block := stream.read(1024**2):
            _deadline_guard(deadline)
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("Unexpected optional archive identity.")


def _rgb(raw, torch, Image, external=False):
    with Image.open(BytesIO(raw)) as im:
        if external:
            if im.format != "TIFF" or im.mode != "RGB" or max(im.size) > 512 or min(im.size) < 64:
                raise ValueError("Unexpected UC Merced image.")
            rgb = im.resize((64, 64), Image.Resampling.BILINEAR)
        else:
            if im.format != "JPEG" or im.size != (64, 64):
                raise ValueError("Unexpected EuroSAT tile.")
            rgb = im.convert("RGB")
        pixels = bytearray(rgb.tobytes())
        return torch.frombuffer(pixels, dtype=torch.uint8).reshape(64, 64, 3).permute(2, 0, 1), sha256(pixels).digest()


def check_capacity(regions):
    """Reject impossible allocations before decoding. Distinct pixels are checked separately."""
    from collections import Counter
    for region, parts in REGIONS.items():
        available = Counter(name.split("_", 1)[0] for name in regions[region])
        required = sum(COUNTS[part] for part in parts)
        for label in LABELS:
            if available[label] < required:
                raise ValueError(f"{region}/{label}: need {required}, manifest has {available[label]}.")


def read_rgb(path, regions, torch, Image, deadline):
    """Entire archive membership checked before sampling. Never persist identifiers."""
    check_capacity(regions)
    chosen = {key: [] for key in COUNTS}
    seen = set()
    with ZipFile(path) as archive:
        entries = {}
        for item in archive.infolist():
            p = PurePosixPath(item.filename)
            if p.suffix.lower() != ".jpg" or p.parent.name not in LABELS:
                continue
            if p.name in entries or not p.name.startswith(p.parent.name + "_") or item.file_size > 262144:
                raise ValueError("Duplicate, oversized or mislabeled RGB tile.")
            entries[p.name] = item
        if set(entries) != set.union(*regions.values()):
            raise ValueError("RGB and spatial manifests disagree.")
        for r, (region, parts) in enumerate(REGIONS.items()):
            for i, label in enumerate(LABELS):
                names = sorted(n for n in regions[region] if n.startswith(label + "_"))
                Random(SEED + r*100 + i).shuffle(names)
                for part in parts:
                    count = 0
                    while names and count < COUNTS[part]:
                        _deadline_guard(deadline)
                        name = names.pop()
                        x, digest = _rgb(archive.read(entries[name]), torch, Image)
                        if digest not in seen:
                            seen.add(digest)
                            chosen[part].append((name, i, x))
                            count += 1
                    if count != COUNTS[part]:
                        raise ValueError(f"Insufficient distinct {label} samples in {region}.")
    splits = {p: (torch.stack([row[2] for row in rows]), torch.tensor([row[1] for row in rows]))
              for p, rows in chosen.items()}
    return splits, {p: [row[0] for row in rows] for p, rows in chosen.items()}, seen


def external_test(path, seen, torch, Image, deadline):
    _verify(path, EXTERNAL, deadline)
    x, y = [], []
    with ZipFile(path) as z:
        for label in ("Forest", "River"):
            folder = "UCMerced_LandUse/Images/" + label.lower()
            members = sorted((item for item in z.infolist()
                              if str(PurePosixPath(item.filename).parent) == folder
                              and item.filename.lower().endswith(".tif")), key=lambda item: item.filename)
            if len(members) != 100:
                raise ValueError("Expected 100 source tiles per external class.")
            for item in members:
                _deadline_guard(deadline)
                if item.file_size > 2**21:
                    raise ValueError("Oversized external tile.")
                tile, digest = _rgb(z.read(item), torch, Image, external=True)
                if digest in seen:
                    raise ValueError("Exact resized duplicate in external assessment.")
                seen.add(digest)
                x.append(tile)
                y.append(LABELS.index(label))
    return torch.stack(x), torch.tensor(y)


def _summaries(x, torch):
    """Global and quadrant means and standard deviations, no coordinates."""
    if x.shape != (13, 64, 64) or not torch.isfinite(x).all():
        raise ValueError("Expected finite 13-band EuroSAT tile.")
    cells = x.reshape(13, 2, 32, 2, 32).permute(0, 1, 3, 2, 4).reshape(13, 4, -1)
    return torch.cat((x.mean((1, 2))[:, None], x.std((1, 2))[:, None],
                      cells.mean(-1), cells.std(-1)), 1)


def spectral_features(path, names, torch, deadline):
    _verify(path, MULTI, deadline)
    from rasterio.io import MemoryFile
    result = {}
    with ZipFile(path) as z:
        entries = {}
        for item in z.infolist():
            p = PurePosixPath(item.filename)
            if p.suffix.lower() != ".tif" or p.name.startswith("."):
                continue
            key = p.stem + ".jpg"
            if key in entries or item.file_size > 2**21:
                raise ValueError("Unexpected multispectral archive member.")
            entries[key] = item
        for part, keys in names.items():
            if part == "policy":
                continue
            rows = []
            for key in keys:
                _deadline_guard(deadline)
                with MemoryFile(z.read(entries[key])) as mem, mem.open() as raster:
                    if (raster.count, raster.height, raster.width) != (13, 64, 64):
                        raise ValueError("Unexpected multispectral dimensions.")
                    rows.append(_summaries(torch.from_numpy(raster.read(out_dtype="float32")), torch))
            result[part] = torch.stack(rows)
    return result
