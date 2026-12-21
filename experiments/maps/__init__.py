"""Independent Maps queue. Does not modify the Arena ledger or Smart checkpoints."""

import gc
import re

import torch
from arena.hardware import compatible, supported
from hl.checkpoint import Pause, check
from hl.data import load, write

from .data import prepare
from .runner import stage


def execute(out, ready, deadline, run_stage):
    reports = {}
    for task in ("land", "drone", "burn"):
        if task not in ready:
            continue
        folder = out / task
        folder.mkdir(exist_ok=True)
        file = folder / "summary.json"
        if not file.exists():
            check(deadline)
            write(out / "progress.json", dict(completed=list(reports), current=task))
            print("Starting", task, flush=True)
            write(file, run_stage(task, folder))
            gc.collect()
            torch.cuda.empty_cache()
        reports[task] = load(file)
        print("Completed", task, flush=True)
    write(out / "summary.json", reports)
    write(out / "progress.json", dict(completed=list(reports), complete=True))


def run(job, root, local, deadline, source, run_id="maps01", rate=0.0):
    if job == "prepare":
        if torch.cuda.is_available():
            raise RuntimeError("Choose CPU")
        return prepare(root, local, deadline, source)
    if job != "maps" or torch.cuda.device_count() != 1 or not supported(torch.cuda.get_device_name(0)):
        raise RuntimeError("Choose a single L4, A100 or G4")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid ID")
    bank = root / "maps-v1" / "data"
    ready = load(bank / "ready.json")
    # Previous payload includes Arena modules. Maps does not use ConvNeXt probes.
    previous = "2c578bcb18323c80a2835b2a6904d4d701962cf7653890b7e424adcf6d081634"
    probe_payload = "efbd999b7a78658faf694ff0c9547224ffe7340c571265c88c81bf0230b6414d"
    fp32_payload = "445c236e2edc78cf0e3368309175e31445311ab60380fffd9fd2ffe82a024849"
    g4_payload = "b4e503bd2bf7ee1f7fcc0d5d50965a296f56b687de656b765823249e2af1a3fa"
    if ready["source"] not in (source, previous, probe_payload, fp32_payload, g4_payload):
        raise ValueError("Run the matching maps_prepare notebook")
    out = bank.parent / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    identity = dict(ready=ready, gpu=gpu, torch=str(torch.__version__))
    path = out / "identity.json"
    if path.exists() and not compatible(load(path), identity):
        raise ValueError("Incompatible run ID")
    write(path, identity)
    sessions = out / "sessions.json"
    write(
        sessions,
        (load(sessions) if sessions.exists() else [])
        + [dict(gpu=gpu, rate=rate, torch=str(torch.__version__))],
    )
    try:
        execute(
            out,
            ready,
            deadline,
            lambda task, folder: stage(task, folder, bank, ready, deadline, rate, gpu),
        )
    except Pause:
        print("Paused. Resume with the same ID", run_id, flush=True)
