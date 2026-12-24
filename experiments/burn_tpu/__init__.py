"""Independent single-chip PJRT trials, versioned private Kaggle output."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
DATA = "burn-tpu-ready.json"
STATE = "burn-tpu-state.json"
ARCHIVE = "geobench_burn_scars.tortilla"
GIB = 1024**3
ATLAS_SHA = {
    "137": "d1ccece6db23b42f1e4d88a4bde0c98ab98e702fd84633673d644e80cdf9ca8e",
    "2026": "f3811c89002b7b4f2a21ad15f13fd9689a539610cdb38757aec8c069db7a3bc4",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def single(root, name):
    found = list(root.rglob(name))
    if len(found) != 1:
        raise ValueError(f"Attach exactly one private {name} input, found {len(found)}")
    return found[0]


def prepare(dest, scratch, source):
    from collections import Counter

    from flagship.data import base_path, fetch_cached, stage_base
    from hl.data import SOURCES, index

    dest.mkdir(exist_ok=True, parents=True)
    url, checksum = SOURCES["burn"]
    archive = fetch_cached(url, dest / ARCHIVE, checksum, float("inf"))
    with archive.open("rb") as f:
        rows = index(f)
    counts = Counter(row["tortilla:data_split"] for row in rows)
    if (
        counts != {"train": 524, "validation": 160, "test": 120}
        or len({r["tortilla:id"] for r in rows}) != 804
    ):
        raise ValueError("Burn Scars split mismatch")
    base_sha = stage_base(dest, scratch, "prithvi_300", float("inf"))
    base, _ = base_path(dest, "prithvi_300")
    write(
        dest / DATA,
        {
            "source": source,
            "archive": checksum,
            "base": base_sha,
            "file": str(base.relative_to(dest)),
            "counts": counts,
        },
    )
    print("CPU ready. Save the full output privately.", flush=True)


def chips():
    for folder, prefix in [(Path("/dev"), "accel"), (Path("/dev/vfio"), "")]:
        if folder.is_dir():
            ids = sorted(
                int(p.name[len(prefix) :])
                for p in folder.glob(prefix + "*")
                if p.name[len(prefix) :].isdigit()
            )
            if ids:
                return ids if prefix else list(range(len(ids)))
    raise RuntimeError("No local TPU chips detected. Select Kaggle TPU VM.")


def environment(chip):
    env = dict(os.environ)
    env.update(
        PJRT_DEVICE="TPU",
        TPU_VISIBLE_CHIPS=str(chip),
        TPU_PROCESS_BOUNDS="1,1,1",
        TPU_CHIPS_PER_PROCESS_BOUNDS="1,1,1",
        TPU_PROCESS_ADDRESSES=f"localhost:{8500 + chip}",
        TPU_PROCESS_PORT=str(8500 + chip),
        TPU_PROCESS_INDEX="0",
        TPU_WORKER_ID="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    return env


def pending(state):
    done = state["done"]
    if state["mode"] == "champions":
        return [
            f"champions03-{s}" for s in (137, 2026) if f"champions03-{s}" not in done
        ]
    trials = [f"hpo-{i:02}" for i in range(16)]
    left = [k for k in trials if k not in done]
    if left:
        return left
    winner = max(trials, key=lambda k: done[k]["validation_miou"])
    if state.setdefault("selection", winner) != winner:
        raise ValueError("Changed validation selection")
    return [f"seed-{s}" for s in state["seeds"] if f"seed-{s}" not in done]


def summary(state):
    if pending(state):
        raise ValueError("Incomplete experiment")
    scores = [r["test_miou"] for r in state["done"].values() if "test_miou" in r]
    return {
        "metric": "mIoU",
        "mode": state["mode"],
        "test_samples": 120,
        "score": mean(scores),
        "std": stdev(scores),
        "selection": state.get("selection"),
        "runs": state["done"],
        "source": state["source"],
    }


def restore(out, identity, prior):
    out.mkdir(exist_ok=True, parents=True)
    if (out / STATE).exists():
        state = read(out / STATE)
    elif prior:
        state = read(prior / STATE)
        if any(state[k] != v for k, v in identity.items()):
            raise ValueError("Wrong previous experiment")
        for key in state["active"]:
            src = prior / key
            for name in ("resume.pt", "result.json", "best.pt", "last.pt", "eval.json"):
                p = src / name
                if p.is_file():
                    (out / key).mkdir(exist_ok=True)
                    shutil.copyfile(p, out / key / name)
        state["part"] += 1
    else:
        state = dict(identity, part=1, active=[], done={})
    if any(state[k] != v for k, v in identity.items()):
        raise ValueError("Source, mode, weights or environment changed")
    write(out / STATE, state)
    return state


def queue(source, mode, minutes, workers, resume):
    from importlib.metadata import version

    from flagship.geobench import REPEAT_SEEDS, search_plan

    ready = single(INPUT, DATA)
    data = ready.parent
    info = read(ready)
    if (
        info["source"] != source
        or sha(data / ARCHIVE) != info["archive"]
        or sha(data / info["file"]) != info["base"]
    ):
        raise ValueError("Damaged or incompatible private CPU output")
    out = WORK / ("burn-tpu-" + mode)
    prior = single(INPUT, STATE).parent if resume else None
    if not resume and any(INPUT.rglob(STATE)):
        raise ValueError("Set RESUME=True to use the attached private output")
    atlas = {}
    if mode == "champions":
        for seed in (137, 2026):
            p = single(INPUT, f"champions03-{seed}/best.safetensors")
            if sha(p) != ATLAS_SHA[str(seed)]:
                raise ValueError("Changed Champions03 weights")
            atlas[str(seed)] = ATLAS_SHA[str(seed)]
    identity = {
        "mode": mode,
        "source": source,
        "ready": sha(ready),
        "atlas": atlas,
        "configs": search_plan(),
        "seeds": list(REPEAT_SEEDS),
        "versions": {
            n: version(n) for n in ("torch", "torch-xla", "terratorch", "geobenchv2")
        },
    }
    state = restore(out, identity, prior)
    devices = chips()[:workers]
    print(
        "Isolated chips",
        devices,
        "part",
        state["part"],
        "completed",
        len(state["done"]),
        flush=True,
    )
    stop = out / "PAUSE"
    end = time.monotonic() + minutes * 60
    # Keep at most three large jobs per saved version, with space for atomic replacement.
    touched = {p.name for p in out.iterdir() if p.is_dir()}
    while True:
        for job in list(state["active"]):
            folder = out / job
            if (folder / "result.json").exists():
                record = read(folder / "result.json")
                for name, expected in record["weights"].items():
                    if sha(folder / name) != expected:
                        raise ValueError("Changed weight file")
                state["done"][job] = dict(record, part=state["part"])
                state["active"].remove(job)
                (folder / "resume.pt").unlink(missing_ok=True)
                touched.add(job)
        left = pending(state)
        write(out / STATE, state)
        if not left:
            report = summary(state)
            write(out / "summary.json", report)
            print("Complete", report["score"], flush=True)
            return
        if stop.exists() or time.monotonic() >= end:
            break
        active = state["active"]
        for key in left:
            if key not in active and len(active) < len(devices) and len(touched) < 3:
                active.append(key)
                touched.add(key)
        if not active:
            break
        if (
            mode == "full"
            and shutil.disk_usage(out).free
            < (6 + 5 * sum(not (out / k / "resume.pt").exists() for k in active)) * GIB
        ):
            raise ValueError("Insufficient free disk for safe checkpoint replacement")
        write(out / STATE, state)
        procs = []
        try:
            for chip, key in zip(devices, active, strict=False):
                cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "burn_tpu.worker",
                    str(data),
                    str(out),
                    key,
                    str(end),
                ]
                print("Starting", key, "chip", chip, flush=True)
                procs.append(subprocess.Popen(cmd, env=environment(chip)))
            while any(p.poll() is None for p in procs):
                if any(p.poll() not in (None, 0) for p in procs):
                    stop.touch()
                time.sleep(2)
        finally:
            if any(p.poll() is None for p in procs):
                stop.touch()
            for p in procs:
                p.wait()
        if any(p.returncode for p in procs):
            raise RuntimeError(
                "TPU worker failed. See traceback above. Preserve this output."
            )
        if any(not (out / k / "result.json").exists() for k in active):
            stop.touch()
    print(
        "Paused. Save private output including all weights. Attach latest output and CPU data with RESUME=True.",
        flush=True,
    )
