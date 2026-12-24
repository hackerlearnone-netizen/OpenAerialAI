"""Private router validation, paired resolution stress tests and RC packaging."""

import sys
from collections import Counter
from pathlib import Path
from time import monotonic

import torch
from auto_e2e import COUNT, RGB, canonical, data_path, load_candidate
from flagship.runner import freeze_json
from hl.checkpoint import Pause, check
from hl.data import fetch, load, write
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from openaerialai import environment_spatial_plan as spatial
from openaerialai.tracks.prepare import _save, digest, read
from openaerialai_studies.public import PUBLIC

from . import BASE, RUN, SOURCE, Ridge, fit, install
from .bundle import export, smoke

# 49eaace used identical CPU data and inference math, but failed serializing the ridge.
LEGACY_CPU = "23b25bed0fdc904def45351a0b766c0ae7eb47ee9e0b360ecbd6297f913bc89f"


def verify_preparation(ready, runtime, locked):
    if ready["runtime"] not in (runtime, LEGACY_CPU) or ready["locked"] != locked:
        raise ValueError("Different runtime or candidate")


def cohort(test, geo):
    if len(set(test)) != len(test) or len(set(geo)) != len(geo):
        raise ValueError("Duplicate geography IDs")
    region = set(geo)
    ids = [i for i, s in enumerate(test) if s in region]
    if not 0 < len(ids) < len(test):
        raise ValueError("Missing region intersection")
    return ids


def prepare(root, out, archive, end):
    base = root / BASE
    plan = load(base / "plan.json")
    if (
        plan["source"] != SOURCE
        or digest(base / "plan.json") != load(base / "locked.json")["plan"]
    ):
        raise ValueError("Changed Auto01")
    info = load(root / "champions-v1/data/ready.json")["inputs"]
    ready = {
        "runtime": digest(archive),
        "locked": digest(base / "locked.json"),
        "validation": {},
    }
    for k in RGB:
        check(end)
        src = info[k]
        p = plan["panels"][k]
        if src["labels"] != p["labels"] or any(
            src["files"][s] != p[s] for s in ("train", "test")
        ):
            raise ValueError("Data mismatch " + k)
        x, _ = read(data_path(root, k), k + "_validation", src["files"]["validation"])
        ids = torch.randperm(len(x), generator=torch.Generator().manual_seed(137))[:256]
        ready["validation"][k] = _save(out, "validation-" + k, x[ids], ids)
        del x
    prefix, _, hashes = PUBLIC["eurosat"]
    name, sha, _ = spatial.SPLITS["test"]
    splits = []
    for url, file, h in [
        (prefix + "test.txt", "test.txt", hashes[2]),
        (spatial.SPLIT_SOURCE + name, "geo.txt", sha),
    ]:
        path = out / file
        fetch(url, path, h, end)
        splits.append(path.read_text().splitlines())
    if info["eurosat"]["manifests"] != list(hashes) or not all(
        len(s) == 5400 for s in splits
    ):
        raise ValueError("Unexpected EuroSAT version")
    ready["regional_subset"] = cohort(*splits)
    freeze_json(out / "ready.json", ready)
    print("Auto02 CPU ready", flush=True)


def low(x):
    size = tuple(max(32, n // 2) for n in x.shape[-2:])
    return F.interpolate(x.float(), size, mode="area").round().to(x.dtype)


def choose(rows):
    # Never trade a validation family or resolution for a better global mean.
    if set(rows) != {k + "/" + v for k in RGB for v in ("native", "half")}:
        raise ValueError("Missing validation panel")
    delta = [r["ridge"] - r["original"] for r in rows.values()]
    return "ridge" if min(delta) >= 0 and max(delta) > 0 else "original"


@torch.inference_mode()
def calibrate(system, out, ready, end):
    file = out / "ridge.safetensors"
    if not file.exists():
        tmp = file.with_suffix(".tmp")
        save_file(fit(system.gate.bank), str(tmp))
        tmp.replace(file)
    gate = Ridge(system.gate, load_file(str(file), device=str(system.device)))
    rows = {}
    for k in RGB:
        x, _ = read(out, "validation-" + k, ready["validation"][k])
        for view in ("native", "half"):
            check(end)
            path = out / f"validation-{k}-{view}.json"
            if not path.exists():
                scores = {"original": 0, "ridge": 0, "n": len(x)}
                for batch in x.split(16):
                    check(end)
                    z = torch.stack(
                        [
                            canonical(i)
                            for i in (batch if view == "native" else low(batch))
                        ]
                    ).to(system.device)
                    scores["original"] += system.gate(z).count(k)
                    scores["ridge"] += gate(z).count(k)
                write(path, scores)
            rows[k + "/" + view] = load(path)
    choice = choose(rows)
    freeze_json(
        out / "policy.json",
        {
            "choice": choice,
            "validation": rows,
            "locked": ready["locked"],
            "sha256": digest(file),
        },
    )
    print("Validation selection", choice, flush=True)


def counts(key, labels, truth, before, after):
    rows = Counter()
    for y, a, b in zip(truth, before, after, strict=True):
        expected = labels[int(y)]
        rows["n"] += 1
        for tag, answer in (("old", a), ("new", b)):
            route = answer.family
            rows[tag + "_route_" + str(route)] += 1
            rows[tag + "_correct"] += int(answer.value == expected)
            rows[tag + "_strict_correct"] += int(
                route == key and answer.value == expected
            )
            rows[tag + "_abstained"] += int(route is None)
            rows[tag + "_wrong_family"] += int(route is not None and route != key)
            rows[tag + "_classification_error"] += int(
                route == key and answer.value != expected
            )
            rows[tag + "_invalid_label"] += int(answer.value not in labels)
        rows["lost"] += int(a.value == expected != b.value)
        rows["gained"] += int(b.value == expected != a.value)
    return rows


def shared_name(value):
    return (
        value.lower().replace("_", "").replace(" ", "")
        if isinstance(value, str)
        else ""
    )


@torch.inference_mode()
def transfer(system, key, x, y, out, policy, end):
    # Diagnostic only. Do not pass test labels to the model or mask its predictions.
    target = {"aid": "resisc45", "resisc45": "aid"}[key]
    known = {shared_name(s) for s in system.labels[target]}
    shared = {i for i, s in enumerate(system.labels[key]) if shared_name(s) in known}
    if not shared:
        raise ValueError("No common classes")
    ids = [i for i, t in enumerate(y.tolist()) if t in shared]
    total = Counter()
    for start in range(0, len(ids), 256):
        file = out / f"transfer-{key}-{start}.json"
        if not file.exists():
            row = Counter()
            block = ids[start : start + 256]
            for pos in range(0, len(block), 16):
                check(end)
                batch = block[pos : pos + 16]
                answers = system.known(target, list(x[batch]))
                for i, a in zip(batch, answers, strict=True):
                    expected = system.labels[key][int(y[i])]
                    row["n"] += 1
                    row["correct"] += int(shared_name(a.value) == shared_name(expected))
            write(file, {"row": row, "policy": policy, "start": start, "source": key})
        saved = load(file)
        if (saved["policy"], saved["start"], saved["source"]) != (policy, start, key):
            raise ValueError("Changed transfer inputs")
        total.update(saved["row"])
    if total["n"] != len(ids) or not len(ids):
        raise ValueError("Incomplete transfer")
    return {
        "fixed_head": target,
        "input_dataset": key,
        "classes": [system.labels[key][i] for i in sorted(shared)],
        "n": len(ids),
        "accuracy": total["correct"] / len(ids),
    }


@torch.inference_mode()
def evaluate(root, out, archive, end):
    ready = load(out / "ready.json")
    runtime = digest(archive)
    verify_preparation(ready, runtime, digest(root / BASE / "locked.json"))
    freeze_json(
        out / "identity.json",
        {"data": digest(out / "ready.json"), "torch": str(torch.__version__)},
    )
    system = load_candidate(root, SOURCE, "cuda:0")
    original = system.gate
    if not (out / "policy.json").exists():
        calibrate(system, out, ready, end)
    selected = install(system, out).gate
    policy = digest(out / "policy.json")
    plan = load(root / BASE / "plan.json")
    subset = set(ready["regional_subset"])
    totals = {}
    diagnostics = {}
    for key in RGB:
        check(end)
        p = plan["panels"][key]
        x, y = read(data_path(root, key), key + "_test", p["test"])
        if len(x) != COUNT[key] or len(y) != len(x):
            raise ValueError("Incomplete panel")
        for view in ("native", "half"):
            name = key + "-" + view
            totals[name] = Counter()
            if key == "eurosat":
                totals["region-" + view] = Counter()
            for i in range(0, len(x), 256):
                check(end)
                path = out / f"{name}-{i}.json"
                if not path.exists():
                    row, region = Counter(), Counter()
                    for start in range(i, min(i + 256, len(x)), 16):
                        check(end)
                        batch = x[start : start + 16]
                        images = list(batch if view == "native" else low(batch))
                        system.gate = original
                        old = system.predict(images)
                        system.gate = selected
                        new = (
                            system.predict(images) if selected is not original else old
                        )
                        truth = y[start : start + 16]
                        row.update(counts(key, p["labels"], truth, old, new))
                        if key == "eurosat":
                            idx = [j for j in range(len(images)) if start + j in subset]
                            region.update(
                                counts(
                                    key,
                                    p["labels"],
                                    truth[idx],
                                    [old[j] for j in idx],
                                    [new[j] for j in idx],
                                )
                            )
                    write(
                        path,
                        {
                            "policy": policy,
                            "start": i,
                            "name": name,
                            "row": row,
                            "region": region,
                        },
                    )
                block = load(path)
                if (
                    block["policy"],
                    block["name"],
                    block["start"],
                    block["row"]["n"],
                ) != (policy, name, i, min(len(x) - i, 256)):
                    raise ValueError("Incompatible block")
                totals[name].update(block["row"])
                if key == "eurosat":
                    totals["region-" + view].update(block["region"])
                print(name, totals[name]["n"], len(x), flush=True)
        if key in ("aid", "resisc45"):
            diagnostics[key] = transfer(system, key, x, y, out, policy, end)
        del x, y
    for c in totals.values():
        for tag in ("old", "new"):
            c[tag + "_accuracy"] = c[tag + "_correct"] / c["n"]
    write(
        out / "summary.json",
        {
            "panels": totals,
            "fixed_head_transfer_only": diagnostics,
            "choice": load(out / "policy.json")["choice"],
            "policy": policy,
            "runtime": runtime,
            "preparation_runtime": ready["runtime"],
            "release_eligible": False,
            "regional_scope": "EuroSAT test intersection only, not unseen territory",
        },
    )
    print("Auto02 evaluation complete", flush=True)


def main(stage, folder, archive, minutes, package):
    root = Path(folder)
    archive = Path(archive)
    out = root / RUN
    out.mkdir(parents=True, exist_ok=True)
    end = monotonic() + int(minutes) * 60
    torch.set_num_threads(2)
    if stage == "prepare":
        prepare(root, out, archive, end)
        return
    if not (out / "summary.json").exists():
        evaluate(root, out, archive, end)
    report = load(out / "summary.json")
    if (
        report["runtime"] != digest(archive)
        or report["policy"] != digest(out / "policy.json")
        or load(out / "policy.json")["locked"] != digest(root / BASE / "locked.json")
    ):
        raise ValueError("Existing Auto02 report belongs to a different candidate")
    if package == "True":
        dest = root / "private-candidates/rc01"
        sha = export(root, archive, dest, end)
        if not (dest / "parity.json").exists():
            smoke(root, dest, sha, "cuda:0", end)
    print("Complete", out / "summary.json", flush=True)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Pause:
        print("Paused. Resume the same revision.", flush=True)
        raise SystemExit(75) from None
