"""Download once in CPU Colab, then copy a verified, fixed cache to local GPU storage."""
from hashlib import md5, sha256
from pathlib import Path
import shutil
from urllib.request import Request, urlopen
from uuid import uuid4

import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from .. import environment_spatial_plan as spatial, environment_gpu_plan as data
from ..environment_gpu import _archive_identity, _deadline_guard, _write_json_atomic
from ..environment_runtime import require_terra_runtime
from ..environment_spatial_data import read_spatial_manifests
from ..landcover_data import COUNTS, LABELS, read_rgb
from ..landcover_suite import EXPERTS
from .models import FAMILY, Classifier, registry

# Original land-cover run, using ordered native bytes followed by class indices.
HASHES = {
    "train": "81df6d39f8276c573bb090b00195890149358e6d58d4d3777ac810619cc2a595",
    "validation": "3d7378f108e8989fddf26d23eb8b9e707a53181526152bca1122d8925e8c8bde",
    "calibration": "37182b622020e0cd76fb09d2a3051bf0cf2ae4e4f8bfa15255092d1256a8d251",
    "policy": "d89c714cf051875868169154120602c1aa2cfe4a32390f46ad0b02a3d3eeb68f",
    "test": "5fb70e566cae4f0855bba11214e70eabc3985ccc1bc548ea50059d32c3263832",
}


def _fetch(url, dest, limit, expected, deadline):
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256() if len(expected) == 64 else md5(usedforsecurity=False)
    part = dest.with_suffix(".part")
    with urlopen(Request(url, headers={"User-Agent": "OpenAerialAI-research"}), timeout=60) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("Unexpected redirect.")
        with part.open("xb") as out:
            while block := response.read(1024**2):
                _deadline_guard(deadline)
                if out.tell() + len(block) > limit:
                    raise ValueError("Oversized source.")
                digest.update(block)
                out.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {dest.name}.")
    part.replace(dest)


def verify(splits):
    if set(splits) != set(HASHES):
        raise ValueError("Missing or extra split.")
    for name, (x, y) in splits.items():
        count = COUNTS[name] * len(LABELS)
        if (x.shape != (count, 3, 64, 64) or y.shape != (count,) or x.dtype != torch.uint8
                or y.dtype != torch.long or sha256(x.numpy().tobytes()+bytes(y.tolist())).hexdigest() != HASHES[name]):
            raise ValueError(f"Unexpected split {name}. Check source and decoder before training.")


def local_cache(cache, local, experts, deadline):
    if not (cache / "ready.json").is_file():
        raise ValueError("Finish CPU preparation and Drive sync before starting the GPU notebook.")
    local.mkdir(parents=True, exist_ok=False)
    for expert in experts:
        _deadline_guard(deadline)
        module = EXPERTS[expert.name]
        folder = local / expert.name
        folder.mkdir()
        filename = module.cfg.MODEL_FILENAME
        shutil.copyfile(cache / expert.name / filename, folder / filename)
        module._weight_identity(folder, deadline)
    path = local / "splits.safetensors"
    shutil.copyfile(cache / path.name, path)
    tensors = load_file(str(path))
    splits = {n: (tensors[n+".x"], tensors[n+".y"]) for n in HASHES}
    verify(splits)
    return splits


def prepare(root, scratch, approval, deadline):
    if approval != "prepare":
        raise PermissionError("Expected CPU preparation approval.")
    runtime = require_terra_runtime()
    cache = root / "cache"
    if (cache / "ready.json").exists():
        print("Existing cache left intact. GPU setup will verify it.")
        return
    scratch.mkdir(parents=True, exist_ok=False)
    files = scratch / "prepared"
    files.mkdir()
    folder = scratch / "manifests"
    for filename, checksum, _ in spatial.SPLITS.values():
        _fetch(spatial.SPLIT_SOURCE + filename, folder / filename,
               spatial.MAX_MANIFEST_BYTES, checksum, deadline)
    regions, identities = read_spatial_manifests(folder, deadline)
    archive = scratch / data.ARCHIVE_NAME
    _fetch("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
           archive, data.MAX_ARCHIVE_BYTES, data.ARCHIVE_MD5, deadline)
    _archive_identity(archive, deadline)
    splits, _, _ = read_rgb(archive, regions, torch, Image, deadline)
    verify(splits)
    save_file({n+"."+suffix: t.contiguous() for n, pair in splits.items()
               for suffix, t in zip(("x", "y"), pair)}, str(files / "splits.safetensors"))
    print("Verified all five RGB split hashes.", flush=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checks = {}
    for expert in registry().select(FAMILY):
        key = expert.name
        cfg = EXPERTS[key].cfg
        _fetch(cfg.MODEL_URL.replace("/blob/", "/resolve/"), files/key/cfg.MODEL_FILENAME,
               cfg.MAX_WEIGHT_BYTES, cfg.MODEL_SHA256, deadline)
        checks[key] = {}
        for method in ("lora", "partial", "full"):
            model = Classifier(expert, expert.loader(files/key, torch.device("cpu"), deadline), method, len(LABELS))
            # Actual model connectivity test on a synthetic tile. No optimizer and no weight update.
            model(torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)).square().mean().backward()
            if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
                       for p in model.encoder.parameters()):
                raise RuntimeError(f"No gradient in {key}/{method}.")
            checks[key][method] = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
            del model
        print("Verified", key, checks[key], flush=True)
    _deadline_guard(deadline)
    root.mkdir(parents=True, exist_ok=True)
    pending = root / ("pending-" + uuid4().hex)
    shutil.copytree(files, pending)
    _write_json_atomic(pending / "ready.json", dict(runtime=runtime, splits=HASHES, manifests=identities, checks=checks))
    pending.rename(cache)
    print("CPU preparation complete", cache, flush=True)
