"""Notebook payload for Kaggle Sensors. Each T4 owns a disjoint set of experts."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")


def unique(pattern):
    paths = list(INPUT.rglob(pattern))
    if len(paths) != 1:
        raise RuntimeError(f"Attach exactly one private output matching {pattern}, found {len(paths)}")
    return paths[0]


def worker(bank, out, lane, deadline, source):
    import torch
    import sensors
    from hl.checkpoint import Pause
    from hl.data import load
    from openaerialai.adaptation import gpu_matches

    if torch.cuda.device_count() != 1 or not gpu_matches("T4", torch.cuda.get_device_name(0)):
        raise RuntimeError("Expected one visible T4 per worker")
    ready = load(bank / "ready.json")
    if ready["source"] != source:
        raise ValueError("Use the matching Sensors preparation")
    sensors.EXPERTS = partition(sensors.EXPERTS, lane)
    out.mkdir(parents=True, exist_ok=True)
    try:
        sensors.execute(bank, out, ready, torch.device("cuda"), deadline)
    except Pause:
        print("Paused lane", lane, flush=True)


def partition(experts, lane):
    return {task: keys[(lane + i) % 2 :: 2] for i, (task, keys) in enumerate(experts.items())}


def gpu_queue(source, minutes, resume):
    import torch

    if torch.cuda.device_count() != 2 or not all(
        "T4" in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise RuntimeError("Select GPU T4 x2")
    if type(minutes) != int or not 5 <= minutes <= 360:
        raise ValueError("Choose 5 to 360 minutes")
    bank = unique("sensors-v1/data/ready.json").parent
    ready = (bank / "ready.json").read_bytes()
    import hashlib

    identity = dict(source=source, ready=hashlib.sha256(ready).hexdigest(), torch=str(torch.__version__))
    out = WORK / "sensors-kaggle"
    if resume and not out.exists():
        old = unique("sensors-kaggle/identity.json").parent
        shutil.copytree(old, out)
    out.mkdir(exist_ok=True)
    meta = out / "identity.json"
    if meta.exists() and json.loads(meta.read_text()) != identity:
        raise ValueError("Incompatible output")
    meta.write_text(json.dumps(identity))
    marker = out / "pause"
    marker.unlink(missing_ok=True)
    children = []
    deadline = time.monotonic() + minutes * 60
    try:
        for lane in range(2):
            args = [
                sys.executable,
                "-u",
                __file__,
                "lane",
                str(bank),
                str(out / str(lane)),
                str(lane),
                str(deadline),
                source,
            ]
            children.append(
                subprocess.Popen(
                    args,
                    start_new_session=True,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=str(lane),
                        HL_PAUSE=str(marker),
                        OMP_NUM_THREADS="2",
                    ),
                )
            )
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                raise RuntimeError("Kaggle worker failed")
            time.sleep(1)
    except KeyboardInterrupt:
        print("Saving both checkpoints. Wait for workers.", flush=True)
    finally:
        marker.touch()
        for child in children:
            child.wait()
    if any(child.returncode for child in children):
        raise RuntimeError("Check worker tracebacks")
    if all(
        (out / str(i) / "progress.json").exists()
        and json.loads((out / str(i) / "progress.json").read_text()).get("complete")
        for i in range(2)
    ):
        merged = {}
        for i in range(2):
            for task, row in json.loads((out / str(i) / "summary.json").read_text()).items():
                merged.setdefault(task, {}).update(row["experts"])
        summary = {
            k: dict(selected=min(v, key=lambda n: v[n]["validation_loss"]), experts=v)
            for k, v in merged.items()
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print("All nine fits complete", out, flush=True)
    else:
        print("Paused. Save the private output before leaving.", flush=True)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "lane":
        worker(Path(args[0]), Path(args[1]), int(args[2]), float(args[3]), args[4])
    elif mode == "prepare":
        from sensors import run

        with TemporaryDirectory() as tmp:
            run("prepare", WORK, Path(tmp), time.monotonic() + 10800, args[0])
    else:
        gpu_queue(args[0], int(args[1]), args[2] == "True")
