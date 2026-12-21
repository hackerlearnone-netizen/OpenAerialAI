"""Private Kaggle Sensors05 dual-T4 continuation jobs."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from hl.data import load, write
from sensors05 import execute, summarize, prepare, validate_bank
from openaerialai.adaptation import gpu_matches
from openaerialai.tracks.prepare import digest

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def unique(pattern):
    paths = list(INPUT.rglob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Attach exactly one private output containing {pattern}, found {len(paths)}")
    return paths[0].parent


def run(version, mode, source, minutes, resume, record):
    deadline = time.monotonic() + 60 * minutes
    if torch.cuda.device_count() != 2 or not all(
        gpu_matches("T4", torch.cuda.get_device_name(i)) for i in range(2)
    ):
        raise RuntimeError("Select T4 x2")
    bank = unique("sensors03-data/ready.json")
    old = unique("sensors03-kaggle/weights.json")
    validate_bank(bank, old, record)
    out = WORK / "sensors05-kaggle"
    identity = dict(source=source, torch=str(torch.__version__), data=digest(bank / "ready.json"))
    meta = out / "identity.json"
    if resume and not meta.exists():
        prior = unique(out.name + "/identity.json")
        if load(prior / "identity.json") != identity:
            raise ValueError("Incompatible training output")
        with TemporaryDirectory(dir=WORK) as tmp:
            staged = Path(tmp) / out.name
            shutil.copytree(prior, staged)
            staged.rename(out)
    if out.exists() and not meta.exists() and any(out.iterdir()):
        raise ValueError("Missing run identity")
    out.mkdir(exist_ok=True)
    if meta.exists() and load(meta) != identity:
        raise ValueError("Incompatible working directory")
    write(meta, identity)
    marker = out / "pause"
    marker.unlink(missing_ok=True)
    children = []
    prepare(out, deadline)
    try:
        for lane in range(2):
            cmd = [
                sys.executable,
                "-u",
                __file__,
                version,
                "lane",
                str(bank),
                str(out),
                str(old),
                str(lane),
                str(deadline),
            ]
            children.append(
                subprocess.Popen(
                    cmd,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(lane), HL_PAUSE=str(marker)),
                    start_new_session=True,
                )
            )
        while any(c.poll() is None for c in children):
            if any(c.poll() not in (0, None) for c in children):
                raise RuntimeError("Worker failed. Check the preceding traceback.")
            time.sleep(1)
    except KeyboardInterrupt:
        print("Waiting for both checkpoints", flush=True)
    finally:
        marker.touch()
        for child in children:
            child.wait()
    if any(c.returncode for c in children):
        raise RuntimeError("Worker failed")
    if all(
        (out / f"lane{i}.json").exists() and load(out / f"lane{i}.json")["complete"] for i in range(2)
    ):
        summarize(out, record)
        print("Complete. Save all private outputs.", flush=True)
    else:
        print("Paused. Save private output files before leaving.", flush=True)


if __name__ == "__main__":
    version, mode, *args = sys.argv[1:]
    record = load(Path(__file__).with_name("record.json"))
    if mode == "lane":
        if torch.cuda.device_count() != 1 or not gpu_matches("T4", torch.cuda.get_device_name(0)):
            raise RuntimeError("Expected one T4 per worker")
        bank, out = map(Path, args[:2])
        execute(bank, Path(args[2]), out, record, int(args[3]), torch.device("cuda"), float(args[4]))
    else:
        run(version, mode, args[0], int(args[1]), args[2] == "True", record)
