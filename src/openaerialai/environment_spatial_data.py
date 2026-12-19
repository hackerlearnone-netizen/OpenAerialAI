"""Read the three exact public split manifests and fixed RGB archive.

No coordinates are requested or stored. Geography is inherited from the
published longitude-based split definition, not estimated from pixels.
Only the three original coarse natural-cover classes are decoded.
"""
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from random import Random
from typing import Any
import re
import zipfile

from . import environment_spatial_plan as cfg
from . import environment_gpu_plan as data
from .environment_confirmatory import _coarse_identity
from .environment_gpu import _candidate_label, _deadline_guard

# The other published classes are recognized only to validate membership
# lists; their imagery is never read or passed to a model.
MANIFEST_LABELS = frozenset(("AnnualCrop", "Forest", "HerbaceousVegetation",
    "Highway", "Industrial", "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"))
_NAME = re.compile(r"([A-Za-z]+)_([0-9]+)\.(?:jpg|tif)")


def _parse_names(raw: bytes) -> set[str]:
    names = set()
    for line in raw.decode("utf-8").splitlines():
        match = _NAME.fullmatch(line.strip())
        if not match or match.group(1) not in MANIFEST_LABELS:
            raise ValueError("Unexpected published split identifier format.")
        name = f"{match.group(1)}_{match.group(2)}.jpg"
        if name in names:
            raise ValueError("Duplicate split identifier.")
        names.add(name)
    return names


def read_spatial_manifests(folder: Path, deadline: float) -> tuple[dict, dict]:
    expected_files = {entry[0] for entry in cfg.SPLITS.values()}
    if not folder.is_dir() or {p.name for p in folder.iterdir()} != expected_files:
        raise ValueError("Provide only the three exact reviewed spatial manifests.")
    groups, identities = {}, {}
    for region, (filename, expected_md5, count) in cfg.SPLITS.items():
        _deadline_guard(deadline)
        path = folder / filename
        if not path.is_file() or not 0 < path.stat().st_size <= cfg.MAX_MANIFEST_BYTES:
            raise ValueError("Unexpected split manifest size.")
        raw = path.read_bytes()
        if md5(raw, usedforsecurity=False).hexdigest() != expected_md5:
            raise ValueError("Published split manifest checksum mismatch.")
        names = _parse_names(raw)
        if len(names) != count:
            raise ValueError("Unexpected published split size.")
        groups[region] = names
        identities[region] = {"md5": expected_md5, "sha256": sha256(raw).hexdigest(), "entries": count}
    regions = list(groups)
    for i, first in enumerate(regions):
        for second in regions[i+1:]:
            if groups[first] & groups[second]:
                raise ValueError("Published geographic split identifiers intersect.")
    return groups, identities


def read_spatial_partitions(archive: Path, regions: dict, torch: Any, Image: Any,
                            deadline: float, *, previous_test: set | None = None) -> dict:
    """Select fixed balanced subsets, with globally disjoint exact coarse content."""
    members, parts = {}, {name: ([], []) for name in cfg.PER_CLASS}
    paired = previous_test is not None
    native = {name: [] for name in parts}
    seen = set()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            label = _candidate_label(member.filename)
            if label is None or member.is_dir():
                continue
            basename = PurePosixPath(member.filename).name
            if basename in members or not 0 < member.file_size <= 256 * 1024:
                raise ValueError("Duplicate identifier or invalid source JPEG size.")
            members[basename] = member
        # Verify the published allowed-category memberships correspond exactly
        # to the original author RGB archive. No other image classes decoded.
        allowed = {}
        for region, names in regions.items():
            allowed[region] = {name for name in names if name.split("_", 1)[0] in data.LABELS}
        if set().union(*allowed.values()) != set(members):
            raise ValueError("Published spatial membership does not exactly match allowed RGB filenames.")
        # Precheck candidate counts before decoding/fitting. The later coarse
        # deduplication can still make a fixed partition infeasible.
        for region, partition_names in cfg.REGION_PARTITIONS.items():
            needed = sum(cfg.PER_CLASS[n] for n in partition_names)
            for label in data.LABELS:
                if sum(name.startswith(label + "_") for name in allowed[region]) < needed:
                    raise ValueError("Insufficient permitted examples in a published spatial region; stop.")
        # Train then validation then test; test content cannot alter any
        # earlier training/development allocations. No coordinates or IDs saved.
        for region_idx, (region, names) in enumerate(cfg.REGION_PARTITIONS.items()):
            slots = [name for name in names for _ in range(cfg.PER_CLASS[name])]
            for class_idx, label in enumerate(data.LABELS):
                candidates = sorted(name for name in allowed[region] if name.startswith(label + "_"))
                Random(cfg.SEED + 100 * region_idx + class_idx).shuffle(candidates)
                accepted = 0
                for basename in candidates:
                    _deadline_guard(deadline)
                    with Image.open(BytesIO(handle.read(members[basename]))) as im:
                        if im.format != "JPEG" or im.size != (64, 64):
                            raise ValueError("Unexpected source image format.")
                        original = im.convert("RGB")
                        rgb = original.resize((data.IMAGE_SIZE, data.IMAGE_SIZE), Image.Resampling.BILINEAR)
                        x = torch.tensor(list(rgb.getdata()), dtype=torch.uint8)
                        x = x.reshape(data.IMAGE_SIZE, data.IMAGE_SIZE, 3).permute(2, 0, 1)
                    ident = _coarse_identity(x)
                    if ident in seen or (paired and region == "test" and ident in previous_test):
                        continue
                    seen.add(ident)
                    xs, ys = parts[slots[accepted]]
                    if paired:
                        pixels = torch.frombuffer(bytearray(original.tobytes()), dtype=torch.uint8)
                        native[slots[accepted]].append(pixels.reshape(64, 64, 3).permute(2, 0, 1))
                    xs.append(x)
                    ys.append(class_idx)
                    accepted += 1
                    if accepted == len(slots):
                        break
                if accepted != len(slots):
                    raise ValueError("Insufficient coarse-distinct permitted examples; stop before training.")
    coarse = {name: (torch.stack(xs), torch.tensor(ys, dtype=torch.long))
            for name, (xs, ys) in parts.items()}
    if not paired:
        return coarse
    return {16: coarse, 64: {n: (torch.stack(xs), coarse[n][1]) for n, xs in native.items()}}
