"""Run a locked Router V2 replay, then repeat the chosen experts with fresh seeds."""

import gc
import re
import torch
from safetensors.torch import load_file
from arena import aggregate, leaderboard, smart
from arena.batching import AutoBatch
from arena.data import dataset
from arena.hardware import compatible, supported
from arena.models import encoder
from arena.trial import fit
from hl.checkpoint import Pause, check
from hl.data import load, write
from openaerialai.tracks.common import resident
from openaerialai.tracks.prepare import digest
from . import router
from .data import OTHER, prepare

REPEATS = (137, 2026)


def replay(bank, out, panels, deadline):
    policies = {}
    path = out / "router_v2.json"
    if path.exists():
        policies = load(path)
    for panel, item in panels.items():
        if panel in OTHER or panel in policies:
            continue
        check(deadline)
        write(
            out / "progress.json",
            dict(stage="router_v2", panel=panel, done=len(policies), complete=False),
        )
        file = bank / (panel + ".safetensors")
        if digest(file) != item["sha"]:
            raise ValueError("Invalid replay data")
        saved = load_file(str(file))
        policy = router.choose(
            {k: saved["validation." + k] for k in item["keys"]}, saved["validation"], deadline
        )
        result = router.evaluate(
            policy, {k: saved["test." + k] for k in item["keys"]}, saved["test"], item["labels"]
        )
        policies[panel] = dict(policy=policy, v1_accuracy=item["v1"], **result)
        write(path, policies)
        print("Router V2", panel, policy["order"], result["test"]["accuracy"], flush=True)
    return policies


def selected(panel, item, policies):
    if panel in OTHER:
        return item["keys"]
    policy = policies[panel]["policy"]
    return list(dict.fromkeys([policy["baseline"], *policy["order"]]))


def execute(bank, out, panels, deadline, get_data, trial):
    policies = replay(bank, out, panels, deadline)
    plan = {p: selected(p, item, policies) for p, item in panels.items()}
    total = len(REPEATS) * sum(map(len, plan.values()))
    done = 0
    results = {}
    for panel, keys in plan.items():
        rows = {k: dict(test=panels[panel]["scores"][k]) for k in keys}
        if panel in policies:
            rows["OpenAerialAI"] = policies[panel]
        results[panel + "-champions-42"] = rows
    for seed in REPEATS:
        for panel, keys in plan.items():
            check(deadline)
            name = f"{panel}-champions-{seed}"
            folder = out / name
            folder.mkdir(exist_ok=True)
            summary = folder / "summary.json"
            if summary.exists():
                results[name] = load(summary)
                done += len(keys)
                continue
            item = panels[panel]
            rows = {}
            data = None
            preds = {}
            for k in keys:
                dest = folder / k
                dest.mkdir(exist_ok=True)
                path = dest / "result.json"
                write(
                    out / "progress.json",
                    dict(
                        stage="champions",
                        done=done,
                        total=total,
                        panel=panel,
                        seed=seed,
                        expert=k,
                        complete=False,
                    ),
                )
                check(deadline)
                if not path.exists():
                    print(f"Champions {done + 1}/{total}", panel, k, seed, flush=True)
                    if data is None:
                        data = get_data(item, name)
                    result = trial(k, dest, data, item, seed)
                    write(path, result)
                rows[k] = load(path)
                if panel in policies:
                    preds[k] = load_file(str(dest / "pred.safetensors"))["test"]
                if digest(dest / "best.safetensors") != rows[k]["fit"]["sha"]:
                    raise ValueError(f"Invalid saved weights for {name}/{k}")
                done += 1
                gc.collect()
                torch.cuda.empty_cache()
            if panel in policies:
                file = bank / (panel + ".safetensors")
                if digest(file) != item["sha"]:
                    raise ValueError("Changed test targets")
                y = load_file(str(file))["test"]
                rows["OpenAerialAI"] = router.evaluate(
                    policies[panel]["policy"], preds, y, item["labels"]
                )
            write(summary, rows)
            results[name] = rows
            del data
            leaderboard(out / "champions.csv", aggregate(results))
    weights = {}
    for seed in REPEATS:
        for panel, keys in plan.items():
            name = f"{panel}-champions-{seed}"
            for key in keys:
                rel = f"{name}/{key}/best.safetensors"
                weights[rel] = dict(
                    sha256=results[name][key]["fit"]["sha"],
                    seed=seed,
                    task=panels[panel]["task"],
                    expert=key,
                    labels=panels[panel]["labels"],
                )
    write(out / "weights.json", weights)
    table = aggregate(results)
    leaderboard(out / "champions.csv", table)
    write(out / "summary.json", table)
    write(out / "progress.json", dict(complete=True, stage="champions", done=done, total=total))
    print("Completed Router V2 and Champions", out, flush=True)


def run(job, root, local, deadline, source, run_id="champions01", rate=0.0):
    base = root / "champions-v1"
    bank = base / "data"
    if job == "prepare":
        if torch.cuda.is_available():
            raise RuntimeError("Select CPU")
        return prepare(root, bank, local, deadline, source)
    if (
        job != "champions"
        or torch.cuda.device_count() != 1
        or not supported(torch.cuda.get_device_name(0))
    ):
        raise RuntimeError("Choose one L4, A100 or G4")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid ID")
    ready = load(bank / "ready.json")
    if ready["source"] != source or set(ready["panels"]) != set(smart.ORDER):
        raise ValueError("Run matching champions_prepare first")
    out = base / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    identity = dict(manifest=digest(bank / "ready.json"), gpu=gpu, torch=str(torch.__version__))
    path = out / "identity.json"
    if path.exists() and not compatible(load(path), identity):
        raise ValueError("Inputs or runtime changed. Use a new ID.")
    write(path, identity)
    sessions = out / "sessions.json"
    write(sessions, (load(sessions) if sessions.exists() else []) + [dict(gpu=gpu, rate=rate)])

    def get_data(item, name):
        data, labels = dataset(root, local / name, ready["inputs"], item["task"], deadline)
        if list(labels) != item["labels"]:
            raise ValueError("Label order changed")
        return resident(data)

    def trial(name, dest, data, item, seed):
        key, method = name.rsplit("-", 1)
        net, width = encoder(root, key, deadline)
        auto = AutoBatch(base / "batch-cache" / source, key, item["task"], method, deadline)
        result = fit(
            net.cuda(),
            width,
            data,
            item["task"],
            item["labels"],
            method,
            seed,
            dest,
            deadline,
            rate,
            auto=auto,
        )
        return dict(result, completed_on=gpu, labels=item["labels"])

    try:
        execute(bank, out, ready["panels"], deadline, get_data, trial)
    except Pause:
        print("Paused. Reopen with the same ID", run_id, flush=True)
