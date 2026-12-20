"""One L4 runtime, serial execution and independent task checkpoints."""

import gc
import re
import shutil

import torch

from openaerialai.adaptation.cache import local_cache
from openaerialai.adaptation.models import FAMILY, registry
from openaerialai.environment_gpu import _deadline_guard, _write_json_atomic
from openaerialai.tracks.common import resident
from openaerialai.tracks.prepare import read
from openaerialai.tracks.spectral import spectral_data
from openaerialai_studies.large import BASE

from .data import load, prepare
from .public import benchmark
from .spatial import fuse, optimize

TASKS = ("D", "E", "F-eurosat", "F-ms", "F-ucmerced", "G-resisc45")


def queue(out, identity, deadline, execute):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "identity.json"
    if manifest.exists() and load(manifest) != identity:
        raise ValueError("Inputs or runtime changed. Choose a new RUN_ID.")
    _write_json_atomic(manifest, identity)
    completed = {}
    for job in TASKS:
        _deadline_guard(deadline)
        folder = out / job
        folder.mkdir(exist_ok=True)
        summary = folder / "summary.json"
        if not summary.exists():
            print("Starting", job, flush=True)
            execute(job, folder)
        report = load(summary)
        completed[job] = (
            report["selected"]
            if job == "D"
            else report["accuracy"]
            if job == "E"
            else {k: v["accuracy"] for k, v in report["groups"].items()}
        )
        _write_json_atomic(out / "progress.json", completed)
        print("Completed", job, completed[job], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    _write_json_atomic(out / "summary.json", completed)


def run(job, root, local, deadline, source, run_id="dg01"):
    if job == "prepare":
        if torch.cuda.is_available():
            raise RuntimeError("Use CPU.")
        torch.set_num_threads(2)
        return prepare(root, local, deadline)
    if (
        job != "D-G"
        or torch.cuda.device_count() != 1
        or not re.search(r"\bL4\b", torch.cuda.get_device_name(0))
    ):
        raise RuntimeError("Use a single L4.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid ID.")
    bank = root / "dg-v1"
    out = bank / "runs" / run_id
    ready = load(bank / "data" / "ready.json")
    identity = dict(
        inputs=ready, source=source, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0)
    )
    local.mkdir(parents=True)

    def execute(job, folder):
        work = local / job
        if job in ("D", "E"):
            if ready["spatial"] != load(root / "tracks-v1" / "data" / "B.json"):
                raise ValueError("Changed B data.")
            prior = root / "tracks-v1" / "data"
            rgb = local_cache(root / "cache", work, registry().select(FAMILY, ["dino"]), deadline)
            rgb["fresh"] = read(prior, "fresh", ready["spatial"]["fresh"])
            ms = resident(spectral_data(prior, ready["spatial"], rgb))
            rgb = resident(rgb)
        else:
            work.mkdir()
        if job in ("D", "E", "F-ms"):
            shutil.copyfile(root / "studies-v2" / "weights" / BASE, work / BASE)
        if job == "D":
            optimize(work, folder, ms, deadline)
        elif job == "E":
            fuse(work, folder, rgb, ms, deadline, load(out / "D" / "summary.json")["selected"])
        else:
            task = job.split("-")[1]
            benchmark(root, work, folder, deadline, task, ready[task])

    queue(out, identity, deadline, execute)
