"""Serial, extendable benchmark matrix. Each cell is an independent resume point."""

import csv
import gc
import re
import statistics
from collections import defaultdict

import torch
from arena.hardware import compatible, supported
from hl.checkpoint import Pause, check
from hl.data import load, write
from hl.stages import cascade, choose
from safetensors.torch import load_file

from openaerialai.tracks.common import resident

from . import smart
from .batching import AutoBatch
from .data import dataset, prepare
from .models import HLS, MASKS, RGB, S2, encoder
from .trial import fit, score

PANELS = {
    "ucmerced": RGB,
    "ms13": S2,
    "ms6": HLS,
    "land": MASKS["land"],
    "burn": MASKS["burn"],
    "spatial": RGB,
    "spatial_ms13": S2,
    "spatial_ms6": HLS,
    "eurosat": RGB,
    "resisc45": RGB,
    "aid": RGB,
    "benv2": RGB,
}
SEEDS = (42, 137, 2026)


def plan(profile):
    methods = {
        "screen": ["frozen"],
        "repeat": ["frozen"],
        "lora": ["lora"],
        "full": ["full"],
        "all": ["frozen", "lora", "full"],
    }[profile]
    for seed in SEEDS[:1] if profile == "screen" else SEEDS:
        for method in methods:
            for panel, keys in PANELS.items():
                task = re.sub(r"ms(13|6)$", "ms", panel)
                yield f"{panel}-{method}-{seed}", task, method, seed, keys


def route(folder, keys, data, labels):
    saved = {key: load_file(str(folder / key / "pred.safetensors")) for key in keys}
    return route_predictions(saved, data, labels)


def route_predictions(saved, data, labels):
    order, ts = choose(
        {k: v["validation"] for k, v in saved.items()}, data["validation"][1].cpu().long()
    )
    y = data["test"][1].cpu().long()
    p, calls = cascade(torch.arange(len(y)), [lambda ids, k=k: saved[k]["test"][ids] for k in order], ts)
    single = saved[order[0]]["test"].argmax(1) == y
    routed = p.argmax(1) == y
    return dict(
        test=score(p, y, labels),
        order=order,
        thresholds=ts,
        simulated_calls=calls,
        calls_per_image=sum(calls) / len(y),
        wins_vs_validation_best=int((routed & ~single).sum()),
        losses_vs_validation_best=int((single & ~routed).sum()),
    )


def aggregate(results):
    groups = defaultdict(list)
    for name, rows in results.items():
        group, seed = name.rsplit("-", 1)
        for key, row in rows.items():
            groups[group, key].append((int(seed), row["test"]))
    table = []
    for (group, key), items in sorted(groups.items()):
        metrics = {}
        for k, v in items[0][1].items():
            if isinstance(v, float):
                values = [row[k] for _, row in items]
                metrics[k] = dict(
                    mean=statistics.mean(values),
                    sd=statistics.stdev(values) if len(values) > 1 else None,
                )
        table.append(dict(group=group, model=key, seeds=[s for s, _ in items], metrics=metrics))
    return table


def leaderboard(path, table):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "panel_method",
                "rank",
                "model",
                "kind",
                "seeds",
                "primary",
                "mean",
                "sd",
                "macro_f1",
                "ece15",
            ]
        )
        groups = defaultdict(list)
        for row in table:
            groups[row["group"]].append(row)
        for group, rows in groups.items():
            metric = next(k for k in ("mean_iou", "macro_ap", "accuracy") if k in rows[0]["metrics"])
            ordered = sorted(rows, key=lambda r: -r["metrics"][metric]["mean"])
            for i, row in enumerate(ordered, 1):
                scores = row["metrics"]
                kind = "simulated routing" if row["model"] == "OpenAerialAI" else "single"
                writer.writerow(
                    [
                        group,
                        i,
                        row["model"],
                        kind,
                        len(row["seeds"]),
                        metric,
                        scores[metric]["mean"],
                        scores[metric]["sd"],
                        scores.get("macro_f1", {}).get("mean"),
                        scores.get("ece15", {}).get("mean"),
                    ]
                )
    tmp.replace(path)


def execute(out, profile, deadline, get_data, trial):
    results = {}
    if profile == "smart":
        queue = smart.plan(out, results, PANELS)
        total = len(smart.ORDER) * len(smart.STAGES)
    else:
        queue = list(plan(profile))
        total = len(queue)
    for index, (name, task, method, seed, keys) in enumerate(queue):
        check(deadline)
        folder = out / name
        folder.mkdir(exist_ok=True)
        file = folder / "summary.json"
        if not file.exists():
            print(index + 1, "/", total, name, flush=True)
            data, labels = get_data(task)
            rows = {}
            for key in keys:
                check(deadline)
                dest = folder / key
                dest.mkdir(exist_ok=True)
                result = dest / "result.json"
                if not result.exists():
                    print(name, key, flush=True)
                    write(result, trial(key, dest, data, labels, task, method, seed))
                rows[key] = load(result)
                # Only the current trial needs its best checkpoint for recovery.
                (dest / "best.safetensors").unlink(missing_ok=True)
                write(
                    out / "progress.json",
                    dict(profile=profile, panel=name, finished=list(rows), total=len(keys)),
                )
                gc.collect()
                torch.cuda.empty_cache()
            if task not in MASKS and task != "benv2":
                if profile == "smart" and method == "full":
                    paths = smart.finalists(out, results, name, rows)
                    saved = {k: load_file(str(p)) for k, p in paths.items()}
                    write(folder / "final_router.json", route_predictions(saved, data, labels))
                elif len(keys) > 1:
                    rows["OpenAerialAI"] = route(folder, keys, data, labels)
            write(file, rows)
            del data
        results[name] = load(file)
        if profile == "smart" and method == "frozen" and seed != 42:
            # Keep the seven-way screen separate from the matched repeat cohort.
            panel = name.rsplit("-", 2)[0]
            baseline = results[panel + "-frozen-42"]
            results[panel + "-repeat-42"] = {k: baseline[k] for k in keys}
            results[f"{panel}-repeat-{seed}"] = results[name]
        table = aggregate(
            {
                k: v
                for k, v in results.items()
                if profile != "smart" or not k.endswith(("-frozen-137", "-frozen-2026"))
            }
        )
        write(out / (profile + ".json"), table)
        leaderboard(out / (profile + ".csv"), table)
    write(out / "progress.json", dict(profile=profile, complete=True, panels=len(results)))
    print("Completed", profile, out / (profile + ".json"), flush=True)


SMART02_SOURCE = "b10e0f2b2db306b6682b74849a1470ddd11850045ce4fa273b6c1fe3ff14d5a8"
PROBE_SOURCE = "68e3228183232454be24b0669cdf6eee46a51e8eb2eccb7714f73781bc2e6e68"


FP32_SOURCE = "34186d527b20417a141ad7690d33f6b3e7df87d8369507a98a47a4eb5b11ba9e"
RESUMABLE_SOURCES = (SMART02_SOURCE, PROBE_SOURCE, FP32_SOURCE)


def resume_compatible(old, current):
    # The ConvNeXt FP32 fix preserves tensor keys, optimizer state and splits.
    if old.get("source") in RESUMABLE_SOURCES:
        old = dict(old, source=current["source"])
    return compatible(old, current)


def prepared_identity(ready, source):
    # c76b55e uses the same prepared tensors and weights. Keep training IDs
    # tied to the executing snapshot even when reusing its CPU manifest.
    previous = "457ca7b24810f436ac176ed64a095ae94550659c969c001dc59f0a2813f26c55"
    if ready["source"] not in (source, previous, *RESUMABLE_SOURCES):
        raise ValueError("Run matching CPU preparation.")
    return dict(ready, source=source)


def run(job, root, local, deadline, source, run_id="arena01", rate=0.0, profile="screen"):
    if job == "prepare":
        if torch.cuda.is_available():
            raise RuntimeError("Choose CPU.")
        return prepare(root, local, deadline, source)
    if job != "arena" or torch.cuda.device_count() != 1 or not supported(torch.cuda.get_device_name(0)):
        raise RuntimeError("Choose one L4, A100 or G4.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid ID")
    bank = root / "arena-v1"
    ready = prepared_identity(load(bank / "ready.json"), source)
    out = bank / ("smart-runs" if profile == "smart" else "runs") / run_id
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(ready, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__))
    path = out / "identity.json"
    if path.exists() and not resume_compatible(load(path), identity):
        raise ValueError("Changed input or code. Use a new RUN_ID.")
    write(path, identity)
    sessions = out / "sessions.json"
    history = load(sessions) if sessions.exists() else []
    history.append(dict(gpu=identity["gpu"], torch=identity["torch"], profile=profile, rate=rate))
    write(sessions, history)
    local.mkdir(parents=True)

    def get_data(task):
        data, labels = dataset(root, local / str(get_data.index), ready["inputs"], task, deadline)
        get_data.index += 1
        return resident(data), labels

    get_data.index = 0

    def trial(key, dest, data, labels, task, method, seed):
        if key == "convnext_t":
            print(key, "verifying SHA-256 and loading timm weights", flush=True)
        net, width = encoder(root, key, deadline)
        if key == "convnext_t":
            print(key, "weights loaded, moving to CUDA", flush=True)
        auto = (
            AutoBatch(bank / "batch-cache" / source, key, task, method, deadline)
            if profile == "smart"
            else None
        )
        report = fit(
            net.cuda(), width, data, task, labels, method, seed, dest, deadline, rate, auto=auto
        )
        return dict(
            report,
            completed_on=identity["gpu"],
            session=len(history),
            labels=labels,
            counts={k: len(v[1]) for k, v in data.items()},
        )

    try:
        execute(out, profile, deadline, get_data, trial)
    except Pause:
        print("Paused. Resume with the same RUN_ID and profile", run_id, profile, flush=True)
