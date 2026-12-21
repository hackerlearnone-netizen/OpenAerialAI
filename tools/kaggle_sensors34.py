"""Private Kaggle CPU preparation and independent dual-T4 continuation jobs."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from hl.data import load, write
from sensors34 import execute
from sensors34.data import prepare03, prepare04
from sensors34.report import summarize

from openaerialai.adaptation import gpu_matches
from openaerialai.tracks.prepare import digest

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def unique(pattern):
    paths = list(INPUT.rglob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Attach exactly one private output containing {pattern}, found {len(paths)}")
    return paths[0].parent


def stage(bank, record):
    prior = unique("sensors-v1/data/ready.json")
    old = unique("sensors02-kaggle/identity.json")
    if (
        digest(prior / "ready.json") != record["cpu"]
        or load(old / "identity.json") != record["identity"]
    ):
        raise ValueError("Expected original Sensors01 CPU and Sensors02 training outputs")

    def copy(src, dest, sha):
        if digest(src) != sha:
            raise ValueError(f"Modified input {src.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    copy(prior / "ready.json", bank / "prior/ready.json", record["cpu"])
    for task, row in record["tasks"].items():
        for split, sha in load(prior / "ready.json")["tasks"][task]["files"].items():
            name = task + "/" + split + ".safetensors"
            copy(prior / name, bank / "prior" / name, sha)
        for k, r in row["experts"].items():
            for file, sha in [("best.safetensors", r["sha256"]), ("pred.safetensors", r["pred_sha"])]:
                name = f"{task}/{k}/{file}"
                copy(old / name, bank / "old" / name, sha)
    copy(old / "moco.pth", bank / "moco.pth", record["weights"]["moco.pth"])


def run(version, mode, source, minutes, resume, record):
    name = "sensors" + version
    if mode == "prepare":
        if torch.cuda.is_available():
            raise ValueError("Select CPU for preparation")
        bank = WORK / (name + "-data")
        bank.mkdir(exist_ok=True)
        (bank / "ready.json").unlink(missing_ok=True)
        deadline = time.monotonic() + 10800
        with TemporaryDirectory() as temp:
            work = Path(temp)
            if version == "04":
                stage(bank, record)
                shutil.copyfile(bank / "moco.pth", work / "moco.pth")
            tasks = (prepare03 if version == "03" else prepare04)(bank, work, deadline)
        write(bank / "ready.json", dict(version=version, source=source, tasks=tasks))
        print("Ready for", name, "Save this private output.", flush=True)
        return
    if torch.cuda.device_count() != 2 or not all(
        gpu_matches("T4", torch.cuda.get_device_name(i)) for i in range(2)
    ):
        raise RuntimeError("Select T4 x2")
    bank = unique(name + "-data/ready.json")
    if load(bank / "ready.json")["source"] != source:
        raise ValueError("Use matching CPU output")
    if version == "04" and digest(bank / "prior/ready.json") != record["cpu"]:
        raise ValueError("Changed parent data")
    out = WORK / (name + "-kaggle")
    identity = dict(source=source, torch=str(torch.__version__), data=digest(bank / "ready.json"))
    meta = out / "identity.json"
    if resume and not meta.exists():
        prior = unique(out.name + "/identity.json")
        if load(prior / "identity.json") != identity:
            raise ValueError("Incompatible training output")
        shutil.copytree(prior, out, dirs_exist_ok=True)
    out.mkdir(exist_ok=True)
    if meta.exists() and load(meta) != identity:
        raise ValueError("Incompatible working directory")
    write(meta, identity)
    marker = out / "pause"
    marker.unlink(missing_ok=True)
    children = []
    deadline = time.monotonic() + 60 * minutes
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
        summarize(version, bank, bank / "prior", bank / "old", out, record)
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
        execute(
            version,
            bank,
            bank / "old",
            bank / "prior",
            out,
            record,
            int(args[2]),
            torch.device("cuda"),
            float(args[3]),
        )
    else:
        run(version, mode, args[0], int(args[1]), args[2] == "True", record)
