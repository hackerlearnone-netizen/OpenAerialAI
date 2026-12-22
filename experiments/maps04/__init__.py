"""Sequential Maps04 detection and segmentation warm starts."""

import gc
import re

import torch
from arena.hardware import compatible
from hl.checkpoint import Pause, check
from hl.data import load, write

from openaerialai.adaptation import gpu_matches
from openaerialai.tracks.prepare import digest

from .data import PARENTS, prepare
from .runner import stage


def execute(out, deadline, run_stage):
    results = {}
    weights = {}
    for task in PARENTS:
        folder = out / task
        folder.mkdir(exist_ok=True)
        file = folder / "summary.json"
        write(out / "progress.json", dict(completed=list(results), current=task))
        if not file.exists():
            check(deadline)
            print("Starting", task, flush=True)
            write(file, run_stage(task, folder))
            gc.collect()
            torch.cuda.empty_cache()
        info = load(file)
        expected = {"best": info["fit"]["sha"]}
        for i in range(1, len(info["fit"]["history"]) + 1):
            key = f"epoch-{i:02d}"
            expected[key] = load(folder / (key + ".json"))["sha"]
        for name, sha in expected.items():
            check(deadline)
            path = folder / (name + ".safetensors")
            if digest(path) != sha:
                raise ValueError("Changed weights " + str(path))
            weights[path.relative_to(out).as_posix()] = sha
        results[task] = info
        write(out / "weights.json", weights)
        print("Completed", task, flush=True)
    write(out / "summary.json", results)
    write(out / "progress.json", dict(completed=list(results), complete=True))
    print("Maps04 complete", flush=True)


def run(job, root, local, deadline, source, run_id="maps04", rate=0.0):
    if job == "prepare":
        try:
            return prepare(root, local, deadline, source)
        except Pause:
            print("Preparation paused. Rerun on CPU to reuse completed chunks.", flush=True)
            return
    if (
        job != "maps04"
        or torch.cuda.device_count() != 1
        or not any(gpu_matches(k, torch.cuda.get_device_name(0)) for k in ("L4", "A100"))
    ):
        raise RuntimeError("Choose one L4 or A100")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid run ID")
    bank = root / "maps04-v1/data"
    ready = load(bank / "ready.json")
    if ready["source"] != source or ready["parents"] != PARENTS:
        raise ValueError("Run matching maps04_prepare first")
    if digest(root / "maps23-v1/runs/maps23/summary.json") != ready["baseline"]:
        raise ValueError("Maps23 report changed since CPU preparation")
    prior = load(root / "maps23-v1/runs/maps23/summary.json")
    if any(prior[k]["fit"]["sha"] != v for k, v in PARENTS.items()):
        raise ValueError("Changed Maps23 reference")
    out = bank.parent / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    identity = dict(
        ready=ready,
        gpu=gpu,
        torch=str(torch.__version__),
        baseline=digest(root / "maps23-v1/runs/maps23/summary.json"),
    )
    path = out / "identity.json"
    if path.exists() and not compatible(load(path), identity):
        raise ValueError("Incompatible run ID")
    write(path, identity)
    sessions = out / "sessions.json"
    write(sessions, (load(sessions) if sessions.exists() else []) + [dict(gpu=gpu, rate=rate)])
    try:
        execute(
            out,
            deadline,
            lambda task, folder: stage(task, folder, root, ready, deadline, rate, gpu, prior[task]),
        )
    except Pause:
        print("Paused. Resume with the same ID", run_id, flush=True)
