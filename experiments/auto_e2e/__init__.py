"""Private Auto01 mixed-input benchmark of the deployable inference path."""

import gc
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch
from arena.models import FP32Linear, Patches, encoder, head, tune
from burn_tpu import ATLAS_SHA
from flagship.runner import freeze_json
from hl.checkpoint import check
from hl.data import load, write
from hl.seg import confusion
from safetensors.torch import load_file
from torch import nn

from openaerialai.tracks.common import restore
from openaerialai.tracks.prepare import _save, digest, read

from .predictor import BURN, PANELS, RGB, Auto, Gate, canonical

SEED = 137
COUNT = {"eurosat": 5400, "aid": 2000, "ucmerced": 420, "resisc45": 6300, "burn": 120}
MODES = ("single", "family", "auto")
BATCH = 16
BLOCK = 256
SHUFFLE = 20261224


def data_path(root, key):
    return (
        root
        / ("dg-v1" if key in ("eurosat", "ucmerced", "resisc45") else "hl-v1")
        / "data"
    )


def expert(root, key, name, record, end):
    path = root / record["file"]
    if digest(path) != record["sha"]:
        raise ValueError(f"Modified model {key}/{name}")
    arch, method = name.rsplit("-", 1)
    net, width = encoder(root, arch, end)
    if key == BURN:
        net = Patches(net, key)
    tune(net, method)
    n = len(record["labels"])
    linear = (
        FP32Linear(width, n) if arch == "convnext_t" else head(width, n, key == BURN)
    )
    model = nn.Sequential(net, linear)
    restore(model, load_file(str(path)))
    return model.eval().requires_grad_(False)


def prepare(root, out, source, end):
    base = root / "champions-v1"
    champs = base / "runs/champions01"
    ready = load(base / "data/ready.json")
    weights = load(champs / "weights.json")
    routes = load(champs / "router_v2.json")
    if digest(base / "data/ready.json") != load(champs / "identity.json")["manifest"]:
        raise ValueError("Champions checkpoint and data do not match")
    plan = {
        "source": source,
        "seed": SEED,
        "panels": {},
        "shuffle": SHUFFLE,
        "batch": BATCH,
    }
    for key in PANELS:
        check(end)
        print("Checking", key, flush=True)
        info = ready["inputs"][key]
        labels = info["labels"]
        if labels != ready["panels"][key]["labels"]:
            raise ValueError("Changed class map")
        if key == BURN:
            p = {
                "baseline": "prithvi_300-full",
                "order": ["prithvi_300-full"],
                "thresholds": [],
            }
        else:
            p = routes[key]["policy"]
        if (
            not 1 <= len(p["order"]) <= 3
            or len(set(p["order"])) != len(p["order"])
            or len(p["thresholds"]) != len(p["order"]) - 1
        ):
            raise ValueError("Invalid policy")
        files = {}
        for name in sorted({p["baseline"], *p["order"]}):
            if key == BURN:
                path = (
                    root
                    / "atlas-v1/runs/atlas"
                    / f"champions03-{SEED}/best.safetensors"
                )
                sha = ATLAS_SHA[str(SEED)]
            else:
                rel = f"{key}-champions-{SEED}/{name}/best.safetensors"
                row = weights[rel]
                if (row["expert"], row["seed"], row["task"], row["labels"]) != (
                    name,
                    SEED,
                    key,
                    labels,
                ):
                    raise ValueError("Expert identity mismatch")
                path = champs / rel
                sha = row["sha256"]
            record = {
                "file": path.relative_to(root).as_posix(),
                "sha": sha,
                "labels": labels,
            }
            model = expert(root, key, name, record, end)
            with torch.inference_mode():
                z = model(torch.zeros(1, 6 if key == BURN else 3, 224, 224))
                if (
                    z.shape != ((1, 2, 224, 224) if key == BURN else (1, len(labels)))
                    or not torch.isfinite(z).all()
                ):
                    raise ValueError("Invalid expert")
            del model
            files[name] = record
        folder = data_path(root, key)
        test = info["files"]["test"]
        if digest(folder / f"{key}_test.safetensors") != test:
            raise ValueError("Damaged private test input")
        panel = {"labels": labels, "policy": p, "models": files, "test": test}
        if key in RGB:
            # No class labels or test images are used to make the gate.
            x, _ = read(folder, key + "_train", info["files"]["train"])
            ids = torch.randperm(
                len(x), generator=torch.Generator().manual_seed(SHUFFLE)
            )[:256]
            panel["train"] = info["files"]["train"]
            panel["references"] = _save(out, "reference-" + key, x[ids], ids)
            del x
        plan["panels"][key] = panel
        gc.collect()
    freeze_json(out / "plan.json", plan)
    print("Auto01 CPU ready", flush=True)


def load_system(root, out, plan, device, end):
    panels = plan["panels"]
    backbone, _ = encoder(root, "large", end)
    backbone.eval().requires_grad_(False).to(device)
    gatefile = out / "gate.json"
    if not gatefile.exists():
        bank = []
        for key in RGB:
            x, _ = read(out, "reference-" + key, panels[key]["references"])
            features = []
            with torch.inference_mode():
                for batch in x.split(BATCH):
                    check(end)
                    features.append(
                        backbone(
                            torch.stack([canonical(i) for i in batch]).to(device)
                        ).cpu()
                    )
            bank.append(torch.cat(features))
            print("Gate references", key, flush=True)
        sha = _save(out, "neighbors", torch.stack(bank), torch.arange(len(RGB)))
        write(gatefile, {"plan": digest(out / "plan.json"), "sha": sha})
    gate = load(gatefile)
    if gate["plan"] != digest(out / "plan.json"):
        raise ValueError("Changed training bank")
    bank, order = read(out, "neighbors", gate["sha"])
    if not torch.equal(order, torch.arange(len(RGB))):
        raise ValueError("Changed family order")
    models = {}
    for key, panel in panels.items():
        for name, record in panel["models"].items():
            check(end)
            print("Loading", key, name, flush=True)
            models[key, name] = expert(root, key, name, record, end).to(device)
    return Auto(
        Gate(backbone, bank.to(device)),
        models,
        {k: v["policy"] for k, v in panels.items()},
        {k: v["labels"] for k, v in panels.items()},
        device,
    )


def tally(rows, key, truth, answer):
    rows["n"] += 1
    rows["coverage"] += int(answer.family is not None)
    rows["route_" + str(answer.family)] += 1
    rows["calls"] += len(answer.calls)
    good = answer.family == key
    rows["routed"] += int(good)
    if key != BURN:
        ok = good and answer.value == truth
        rows["correct"] += int(ok)
        return int(ok)
    # Unanswered pixels count as false negatives, never silently dropped.
    valid = truth != 255
    if not good:
        for i in range(2):
            rows[f"union{i}"] += int((truth == i).sum())
        return 0.0
    cm = confusion(answer.value, truth, 2)
    for i in range(2):
        rows[f"intersection{i}"] += int(cm[i, i])
        rows[f"union{i}"] += int(cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
    return (
        float((answer.value[valid] == truth[valid]).float().mean())
        if valid.any()
        else 0.0
    )


def result(row, key):
    n = row["n"]
    if not n:
        raise ValueError("Empty test")
    score = (
        sum(row[f"intersection{i}"] / max(1, row[f"union{i}"]) for i in range(2)) / 2
        if key == BURN
        else row["correct"] / n
    )
    return {
        "metric": "mIoU" if key == BURN else "accuracy",
        "score": score,
        "n": n,
        "coverage": row["coverage"] / n,
        "route_accuracy": row["routed"] / n,
        "mean_expert_calls": row["calls"] / n,
        "routes": {k[6:]: v for k, v in row.items() if k.startswith("route_")},
    }


def block(system, records, data):
    rows = defaultdict(Counter)
    timings = []
    for start in range(0, len(records), BATCH):
        keys = records[start : start + BATCH]
        inputs = [data[k][0][idx] for k, idx in keys]
        sync(system.device)
        begin = perf_counter()
        routed = system.predict(inputs)
        sync(system.device)
        timings.append([len(inputs), perf_counter() - begin])
        if len(routed) != len(keys):
            raise ValueError("Missing response slots")
        for key in PANELS:
            ids = [i for i, (k, _) in enumerate(keys) if k == key]
            if not ids:
                continue
            images = [inputs[i] for i in ids]
            single = system.known(key, images, single=True)
            family = system.known(key, images)
            for j, i in enumerate(ids):
                truth = data[key][1][keys[i][1]]
                if key != BURN:
                    truth = system.labels[key][int(truth)]
                scores = [
                    tally(rows[key + "." + mode], key, truth, a)
                    for mode, a in zip(
                        MODES, (single[j], family[j], routed[i]), strict=True
                    )
                ]
                for name, u, v in [
                    ("family_vs_single", scores[1], scores[0]),
                    ("auto_vs_family", scores[2], scores[1]),
                ]:
                    rows[key + ".paired"][name + "_wins"] += int(u > v)
                    rows[key + ".paired"][name + "_losses"] += int(u < v)
    return {"counts": dict(rows), "batches": timings}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize(parts):
    rows = defaultdict(Counter)
    times = []
    for part in parts:
        for name, c in part["counts"].items():
            rows[name].update(c)
        times.extend(part["batches"])
    results = {}
    for key in PANELS:
        modes = {m: result(rows[key + "." + m], key) for m in MODES}
        if any(m["n"] != COUNT[key] for m in modes.values()):
            raise ValueError("Incomplete panel")
        modes["auto_minus_family_pp"] = 100 * (
            modes["auto"]["score"] - modes["family"]["score"]
        )
        modes["paired"] = dict(rows[key + ".paired"])
        results[key] = modes
    seconds = sum(t for _, t in times)
    return {
        "panels": results,
        "auto_seconds": seconds,
        "auto_images_per_second": sum(n for n, _ in times) / seconds,
        "median_batch_ms": median(t for _, t in times) * 1000,
    }


def load_candidate(root, source, device):
    """Load the locked candidate for new inputs, independently of evaluation data."""
    root = Path(root)
    out = root / "auto-v1/runs/auto01"
    plan = load(out / "plan.json")
    locked = load(out / "locked.json")
    if (
        plan["source"] != source
        or locked["plan"] != digest(out / "plan.json")
        or locked["gate"] != digest(out / "gate.json")
    ):
        raise ValueError("Changed package")
    if locked["torch"] != str(torch.__version__) or any(
        version(k) != v for k, v in locked["software"].items()
    ):
        raise ValueError("Changed runtime")
    return load_system(root, out, plan, torch.device(device), float("inf"))


def benchmark(root, out, source, end, rate):
    if not torch.cuda.is_available() or not any(
        k in torch.cuda.get_device_name() for k in ("L4", "A100")
    ):
        raise ValueError("Use L4 or A100")
    plan = load(out / "plan.json")
    if plan["source"] != source:
        raise ValueError("Run matching Auto01 CPU preparation")
    device = torch.device("cuda:0")
    identity = {
        "plan": digest(out / "plan.json"),
        "torch": str(torch.__version__),
        "software": {
            k: version(k)
            for k in ("timm", "transformers", "terratorch", "open-clip-torch")
        },
    }
    freeze_json(out / "runtime.json", identity)
    if (out / "summary.json").exists():
        print("Already complete", out, flush=True)
        return
    system = load_system(root, out, plan, device, end)
    identity["gate"] = digest(out / "gate.json")
    freeze_json(out / "locked.json", identity)
    data = {}
    records = []
    for key, panel in plan["panels"].items():
        check(end)
        x, y = read(data_path(root, key), key + "_test", panel["test"])
        if len(x) != COUNT[key] or len(x) != len(y):
            raise ValueError("Test count mismatch")
        data[key] = x, y
        records.extend((key, i) for i in range(len(x)))
    Random(SHUFFLE).shuffle(records)
    gpu = torch.cuda.get_device_name()
    profile = out / ("latency-" + gpu.replace("/", "_") + ".json")
    if not profile.exists():
        probes = [data[k][0][i] for i in range(10) for k in PANELS]
        system.predict(probes[:5])
        sync(device)
        times = []
        torch.cuda.reset_peak_memory_stats()
        for image in probes:
            check(end)
            begin = perf_counter()
            system.predict([image])
            sync(device)
            times.append((perf_counter() - begin) * 1000)
        write(
            profile,
            {
                "gpu": gpu,
                "n": len(times),
                "p50_ms": median(times),
                "p95_ms": sorted(times)[47],
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            },
        )
    parts = []
    for start in range(0, len(records), BLOCK):
        check(end)
        file = out / f"block-{start:05}.json"
        if not file.exists():
            torch.cuda.reset_peak_memory_stats()
            part = block(system, records[start : start + BLOCK], data)
            write(
                file,
                dict(
                    part,
                    gpu=gpu,
                    rate=rate,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    locked=digest(out / "locked.json"),
                ),
            )
        part = load(file)
        if part["locked"] != digest(out / "locked.json"):
            raise ValueError("Different evaluation package")
        parts.append(part)
        print(
            "Verified", min(start + BLOCK, len(records)), "/", len(records), flush=True
        )
    report = summarize(parts)
    report["auto_inference_cu_estimate"] = (
        sum(p["rate"] * sum(t for _, t in p["batches"]) / 3600 for p in parts)
        if all(p["rate"] for p in parts)
        else None
    )
    report["by_device"] = {}
    for name in sorted({p["gpu"] for p in parts}):
        batches = [b for p in parts if p["gpu"] == name for b in p["batches"]]
        report["by_device"][name] = {
            "n": sum(n for n, _ in batches),
            "seconds": sum(t for _, t in batches),
        }
    report.update(
        package=identity,
        scope="Auto01 closed-set private candidate, internal splits",
        external_comparison_complete=False,
        peak_bytes=max(p["peak_bytes"] for p in parts),
        devices=sorted({p["gpu"] for p in parts}),
        latency=[load(f) for f in sorted(out.glob("latency-*.json"))],
    )
    write(out / "summary.json", report)
    print("Complete", out / "summary.json", flush=True)
