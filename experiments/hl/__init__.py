"""Resumable serial H–L experiment queue, one L4."""

import gc
import re
import shutil
from pathlib import PurePosixPath
from time import monotonic

import torch

from openaerialai.environment_gpu import _deadline_guard
from openaerialai.tracks.common import resident
from openaerialai.tracks.prepare import digest, read
from openaerialai_studies.large import BASE
from openaerialai_studies.public import SPLITS

from .data import WEIGHTS, load, prepare, write
from .seg import segment
from .stages import aerial, optimize, route
from .transfer import aid, ben

QUEUE = {
    "H": ("ms", optimize),
    "I": ("resisc45", aerial),
    "J": ("resisc45", route),
    "K-aid": ("aid", aid),
    "K-benv2": ("benv2", ben),
    "L-land": ("land", segment),
    "L-burn": ("burn", segment),
}


def serial(out, identity, deadline, execute):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "identity.json"
    if path.exists() and load(path) != identity:
        raise ValueError("Inputs changed. Use a new RUN_ID.")
    write(path, identity)
    reports = {}
    for name in QUEUE:
        _deadline_guard(deadline)
        folder = out / name
        folder.mkdir(exist_ok=True)
        file = folder / "summary.json"
        if not file.exists():
            start = monotonic()
            print("Starting", name, flush=True)
            report = execute(name, folder)
            write(file, dict(report, seconds_this_attempt=monotonic() - start))
        reports[name] = load(file)
        print("Completed", name, flush=True)
        write(out / "progress.json", list(reports))
        gc.collect()
        torch.cuda.empty_cache()
    write(out / "summary.json", reports)
    print("H through L complete", out / "summary.json", flush=True)


def run(job, root, local, deadline, source, run_id="hl01", rate=0.0):
    if job == "prepare":
        if torch.cuda.is_available():
            raise RuntimeError("Use CPU for preparation.")
        return prepare(root, local, deadline)
    if (
        job != "H-L"
        or torch.cuda.device_count() != 1
        or not re.search(r"\bL4\b", torch.cuda.get_device_name(0))
    ):
        raise RuntimeError("Only one L4 supported.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid ID.")
    bank = root / "hl-v1" / "data"
    ready = load(bank / "ready.json")
    out = bank.parent / "runs" / run_id
    identity = dict(
        source=source, inputs=ready, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__)
    )
    local.mkdir(parents=True)

    def execute(name, folder):
        task, fn = QUEUE[name]
        if name == "H":
            shutil.copyfile(root / "studies-v2" / "weights" / BASE, local / BASE)
        if name in ("I", "J", "K-aid", "K-benv2") and not (local / "small").exists():
            shutil.copytree(root / "cache" / "dino", local / "small")
        if name in ("I", "J", "K-aid"):
            for key, (_, _, file, sha) in WEIGHTS.items():
                dest = local / key
                if not dest.exists():
                    dest.mkdir()
                    path = dest / PurePosixPath(file).name
                    shutil.copyfile(bank / key / path.name, path)
                    if digest(path) != sha:
                        raise ValueError("Modified encoder " + key)
        info = ready[task]
        src = root / "dg-v1" / "data" if task in ("ms", "resisc45") else bank
        data = resident({k: read(src, task + "_" + k, info["files"][k]) for k in SPLITS})
        result = fn(local, folder, data, info["labels"], deadline)
        if name == "J":
            for row in result["methods"].values():
                row["estimated_inference_cu_per_1000"] = rate * row["seconds_per_1000"] / 3600
            result["rate_cu_per_hour"] = rate
        return dict(result, labels=info["labels"], counts=info["counts"])

    serial(out, identity, deadline, execute)
