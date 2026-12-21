"""Kaggle driver, embedded in a private Sensors02 notebook."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from hl.data import load, write
from sensors02 import parents, summarize, transfer_weights, worker

from openaerialai.adaptation import gpu_matches

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/sensors02-kaggle")


def unique(pattern):
    matches = list(INPUT.rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(
            f"Attach exactly one private output containing {pattern}, found {len(matches)}"
        )
    return matches[0].parent


def run(record, source, minutes, resume, transfer):
    if torch.cuda.device_count() != 2 or not all(
        gpu_matches("T4", torch.cuda.get_device_name(i)) for i in range(2)
    ):
        raise RuntimeError("Select GPU T4 x2")
    bank = unique("sensors-v1/data/ready.json")
    old = unique("sensors-kaggle/identity.json")
    parents(bank, old, record)
    print("Verified Sensors01 data identity and all nine fitted weights.", flush=True)
    identity = dict(source=source, torch=str(torch.__version__), transfer=transfer)
    if resume and not (OUT / "identity.json").exists():
        prior = unique("sensors02-kaggle/identity.json")
        if load(prior / "identity.json") != identity:
            raise RuntimeError("Use matching Sensors02 code, transfer setting and Torch runtime")
        shutil.copytree(prior, OUT, dirs_exist_ok=True)
    OUT.mkdir(exist_ok=True)
    meta = OUT / "identity.json"
    if meta.exists() and load(meta) != identity:
        raise RuntimeError("Incompatible local run")
    write(meta, identity)
    marker = OUT / "pause"
    marker.unlink(missing_ok=True)
    deadline = time.monotonic() + 60 * minutes
    if transfer:
        print("Checking pretrained Sentinel-1 MoCo backbone", flush=True)
        transfer_weights(OUT, deadline)
    children = []
    try:
        for lane in range(2):
            cmd = [
                sys.executable,
                "-u",
                __file__,
                "lane",
                str(bank),
                str(old),
                str(lane),
                str(deadline),
                str(transfer),
            ]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(lane), HL_PAUSE=str(marker))
            children.append(subprocess.Popen(cmd, env=env, start_new_session=True))
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (0, None) for p in children):
                raise RuntimeError("Worker failed. Check the preceding traceback.")
            time.sleep(1)
    except KeyboardInterrupt:
        print("Pausing both workers", flush=True)
    finally:
        marker.touch()
        for p in children:
            p.wait()
    if any(p.returncode for p in children):
        raise RuntimeError("Sensors02 worker failed")
    if all(
        (OUT / f"lane{i}.json").exists() and load(OUT / f"lane{i}.json")["complete"] for i in range(2)
    ):
        summarize(bank, OUT, record, transfer)
        print("Sensors02 complete. Save the private output.", flush=True)
    else:
        print("Paused. Save private output files before leaving Kaggle.", flush=True)


if __name__ == "__main__":
    record = load(Path(__file__).with_name("record.json"))
    if sys.argv[1] == "lane":
        if torch.cuda.device_count() != 1 or not gpu_matches("T4", torch.cuda.get_device_name()):
            raise RuntimeError("Each worker needs one T4")
        bank, old, lane, deadline, transfer = sys.argv[2:]
        worker(
            Path(bank),
            Path(old),
            OUT,
            record,
            int(lane),
            float(deadline),
            transfer == "True",
            torch.device("cuda"),
        )
    else:
        source, minutes, resume, transfer = sys.argv[1:]
        run(record, source, int(minutes), resume == "True", transfer == "True")
