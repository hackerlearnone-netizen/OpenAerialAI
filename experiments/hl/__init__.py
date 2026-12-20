"""Resumable serial H–L experiment queue on L4 or A100."""

import gc
import re
import shutil
from pathlib import PurePosixPath
from time import monotonic

import torch

from openaerialai.adaptation import gpu_matches
from openaerialai.tracks.common import resident
from openaerialai.tracks.prepare import digest, read
from openaerialai_studies.large import BASE
from openaerialai_studies.public import SPLITS

from .checkpoint import Pause, check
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


LEGACY_SOURCE = "3ab783400e47602e86a84616327a6375a995a7e81c6ab3cefe96e1f0371b151b"


def supported(name):
    return any(gpu_matches(key, name) for key in ("L4", "A100"))


def compatible(previous, current):
    old = dict(previous)
    new = dict(current)
    for item in (old, new):
        if "gpu" in item and not supported(item.pop("gpu")):
            return False
        if "torch" in item:
            item["torch"] = item["torch"].split("+")[0]
    # The optional Smart backward callback leaves the original H–L loop unchanged.
    if old.get("source") in (LEGACY_SOURCE, "770bc281593822d11e5debaefa86daa6cb257e65e67d62f91b6a50c6e4b113b1") and "source" in new:
        old["source"] = new["source"]
    return old == new


def serial(out, identity, deadline, execute):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "identity.json"
    if path.exists() and not compatible(load(path), identity):
        raise ValueError("Inputs changed. Use a new RUN_ID.")
    sessions = out / "sessions.json"
    history = load(sessions) if sessions.exists() else []
    if not history and path.exists():
        history.append({k: v for k, v in load(path).items() if k != "inputs"})
    history.append({k: v for k, v in identity.items() if k != "inputs"})
    write(sessions, history)
    write(path, identity)
    reports = {}
    for name in QUEUE:
        check(deadline)
        folder = out / name
        folder.mkdir(exist_ok=True)
        file = folder / "summary.json"
        if not file.exists():
            start = monotonic()
            print("Starting", name, flush=True)
            report = execute(name, folder)
            write(
                file,
                dict(report, seconds_this_attempt=monotonic() - start, completed_on=identity.get("gpu")),
            )
            (folder / "resume.pt").unlink(missing_ok=True)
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
    if job != "H-L" or torch.cuda.device_count() != 1 or not supported(torch.cuda.get_device_name(0)):
        raise RuntimeError("Choose a single L4 or A100.")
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

    try:
        serial(out, identity, deadline, execute)
    except Pause:
        print("Paused. Resume with the same RUN_ID:", run_id, flush=True)
