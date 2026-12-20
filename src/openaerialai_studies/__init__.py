"""Private Drive staging. All accelerator jobs are L4-only and read independent inputs."""

import json
import re
from pathlib import Path

import torch

from openaerialai.adaptation.cache import local_cache
from openaerialai.adaptation.models import FAMILY, registry
from openaerialai.environment_gpu import _write_json_atomic
from openaerialai.environment_runtime import require_terra_runtime
from openaerialai.landcover_data import SEED
from openaerialai.tracks.prepare import read
from openaerialai.tracks.spectral import spectral_data

from .compare import checkpoint, find_runs, fusion, stability
from .engine import setup
from .large import prepare_screen, screen
from .public import PUBLIC, benchmark, prepare_public


def binding(root, a, b):
    pa, pb = find_runs(root, a, b)
    ids = {f"dino-r16-s{s}": checkpoint(pa, f"dino-r16-s{s}")["sha256"] for s in range(SEED, SEED + 3)}
    ids["terra-lora"] = checkpoint(pb, "terra-lora")["sha256"]
    return dict(a=pa.name, b=pb.name, weights=ids)


def run(
    job, root, local, deadline, source, run_id="study01", scope="", a="auto", b="auto", task="ucmerced"
):
    root, local = Path(root), Path(local)
    if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,48}", v) for v in (run_id, a, b)):
        raise ValueError("Use folder names only.")
    if job == "prepare":
        if torch.cuda.is_available() or scope not in ("three", "three+public", "public", "screen"):
            raise ValueError("Choose a CPU preparation scope.")
        require_terra_runtime()
        local.mkdir(parents=True)
        if scope.startswith("three"):
            print("Verified original runs", binding(root, a, b), flush=True)
            bank = root / "tracks-v1" / "data"
            rgb = local_cache(
                root / "cache", local / "cache", registry().select(FAMILY, ["dino", "terra"]), deadline
            )
            info = json.loads((bank / "B.json").read_text())
            rgb["fresh"] = read(bank, "fresh", info["fresh"])
            spectral_data(bank, info, rgb)
            ext = json.loads((bank / "A.json").read_text())
            read(bank, "external", ext["external"])
            if ext["fresh"] != info["fresh"]:
                raise ValueError("A/B use different holdouts.")
        if scope != "public":
            prepare_screen(root, local, deadline)
        if "public" in scope:
            prepare_public(root, local, deadline)
        print("Prepared", scope, flush=True)
        return
    if torch.cuda.device_count() != 1 or not re.search(r"\bL4\b", torch.cuda.get_device_name(0)):
        raise RuntimeError("Use a dedicated L4 session.")
    if job == "benchmark":
        if task not in PUBLIC:
            raise ValueError("Unknown benchmark.")
        run_id = f"{task}-{run_id}"
    out, rgb, ms = setup(root, local, job, run_id, deadline, source)
    if job == "stability":
        stability(out, local, rgb, deadline)
    elif job == "fusion":
        refs = binding(root, a, b)
        path = out / "inputs.json"
        if path.exists() and json.loads(path.read_text()) != refs:
            raise ValueError("Prior weights changed. Choose a new run ID.")
        _write_json_atomic(path, refs)
        fusion(root, out, local, rgb, ms, deadline, refs["a"], refs["b"])
    elif job == "screen":
        screen(root, local, out, ms, deadline)
    elif job == "benchmark":
        benchmark(root, local, out, deadline, task)
