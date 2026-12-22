"""Two independent, resumable queues with validation-selected experts."""

import gc

import torch
from hl.checkpoint import Pause, check
from hl.data import load, write

from openaerialai.tracks.prepare import digest

from .external import external
from .runner import trial

LANES = (
    (
        ("search", "avg"),
        ("reid", "gem"),
        ("tracking", "motion"),
        ("tracking", "memory"),
        ("tracking", "velocity"),
        ("integration", "pipeline"),
    ),
    (
        ("reid", "avg"),
        ("search", "dual"),
        ("search", "gem"),
        ("reid", "dual"),
        ("thermal", "42"),
        ("thermal", "137"),
        ("thermal", "2026"),
    ),
)


def verify(folder):
    row = load(folder / "result.json")

    if digest(folder / row["prediction"]) != row["sha"]:
        raise ValueError("Changed predictions")
    if row.get("evaluation_only"):
        if row["prediction"] == "sequences.json":
            for seq, sha in load(folder / row["prediction"]).items():
                meta = folder / (seq + ".json")
                if digest(meta) != sha or digest(meta.with_suffix(".safetensors")) != load(meta)["sha"]:
                    raise ValueError("Changed sequence index")
        return row, {}
    fit = load(folder / "fit.json")
    weights = {"best.safetensors": fit["sha"]}
    for i in range(1, fit["config"]["epochs"] + 1):
        name = f"epoch-{i:02d}"
        weights[name + ".safetensors"] = load(folder / (name + ".json"))["sha"]
    for name, sha in weights.items():
        if digest(folder / name) != sha:
            raise ValueError("Changed weights " + str(folder / name))
    return row, weights


def execute(bank, out, lane, device, deadline):
    queue = LANES[lane]
    progress = out / f"lane{lane}.json"
    try:
        for i, (task, kind) in enumerate(queue):
            check(deadline)
            folder = out / task / kind
            folder.mkdir(parents=True, exist_ok=True)
            write(progress, dict(done=i, total=len(queue), complete=False, current=[task, kind]))
            if not (folder / "result.json").exists():
                print("Lane", lane, task, kind, flush=True)
                if task in ("thermal", "integration"):
                    external(bank, out, folder, task, kind, device, deadline)
                else:
                    trial(bank, folder, task, kind, device, deadline)
                gc.collect()
                torch.cuda.empty_cache()
            verify(folder)
        write(progress, dict(done=len(queue), total=len(queue), complete=True))
    except Pause:
        print("Paused lane", lane, flush=True)


def summarize(out):
    summary = {}
    weights = {}
    for queue in LANES:
        for task, kind in queue:
            row, index = verify(out / task / kind)
            summary.setdefault(task, {})[kind] = row
            weights.update({f"{task}/{kind}/{k}": v for k, v in index.items()})
    for task, rows in summary.items():
        if task in ("thermal", "integration"):
            print(task, {k: r["test"] for k, r in rows.items()}, flush=True)
            continue
        selected = max(rows, key=lambda k: rows[k]["score"])
        print(task, "validation choice", selected, rows[selected]["test"], flush=True)
        rows["selected"] = selected
    write(out / "weights.json", weights)
    write(out / "summary.json", summary)
