"""Private Kaggle Sensors76 through Sensors78 dual-T4 continuation jobs."""

import os
import shutil
import subprocess
import sys
import time
from importlib.metadata import version as package_version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from hl.checkpoint import Pause
from hl.data import load, write
from sensors76 import execute, prepare, summarize

from openaerialai.adaptation import gpu_matches
from openaerialai.tracks.prepare import digest

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def unique(pattern):
    paths = list(INPUT.rglob(pattern))
    if len(paths) != 1:
        raise ValueError(
            f"Attach exactly one private output containing {pattern}, found {len(paths)}"
        )
    return paths[0].parent


def run(version, mode, source, minutes, resume, record):
    deadline = time.monotonic() + 60 * minutes
    if mode == "prepare":
        if torch.cuda.is_available():
            raise ValueError("Select CPU")
        bank = WORK / "sensors76-data"
        prior = (
            unique("sensors04-data/prior/ready.json")
            if any(INPUT.rglob("sensors04-data/prior/ready.json"))
            else unique("sensors-v1/data/ready.json"),
            unique("sensors04-kaggle/identity.json"),
        )
        meta = bank / "preparation.json"
        if resume and not meta.exists():
            saved = unique("sensors76-data/preparation.json")
            if load(saved / "preparation.json") != {"source": source}:
                raise ValueError("Different CPU version")
            with TemporaryDirectory(dir=WORK) as tmp:
                staged = Path(tmp) / bank.name
                shutil.copytree(saved, staged)
                staged.rename(bank)
        if meta.exists() and load(meta) != {"source": source}:
            raise ValueError("Different CPU workspace")
        bank.mkdir(exist_ok=True)
        write(meta, {"source": source})
        import signal

        marker = WORK / "pause76"
        marker.unlink(missing_ok=True)
        os.environ["HL_PAUSE"] = str(marker)
        signal.signal(signal.SIGINT, lambda *_: marker.touch())
        try:
            prepare(bank, prior, record, source, deadline)
        except Pause:
            print(
                "Paused. Rerun CPU preparation. Completed datasets are reusable.",
                flush=True,
            )
        return
    if torch.cuda.device_count() != 2 or not all(
        gpu_matches("T4", torch.cuda.get_device_name(i)) for i in range(2)
    ):
        raise RuntimeError("Select T4 x2")
    bank = unique("sensors76-data/ready.json")
    if load(bank / "ready.json")["source"] != source:
        raise ValueError("Use matching Sensors76-78 CPU output")
    assets = load(bank / "ready.json")["assets"]
    expected = {
        f"{task}/{split}.safetensors": sha
        for task, item in record["prior"]["tasks"].items()
        for split, sha in item["files"].items()
    }
    expected.update(record["weights"])
    if expected != assets:
        raise ValueError("Different input manifest")
    for name, sha in expected.items():
        if digest(bank / name) != sha:
            raise ValueError("Modified input " + name)
    out = WORK / "sensors76-kaggle"
    identity = {
        "source": source,
        "torchvision": package_version("torchvision"),
        "torch": str(torch.__version__),
        "data": digest(bank / "ready.json"),
    }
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
                    env=dict(
                        os.environ, CUDA_VISIBLE_DEVICES=str(lane), HL_PAUSE=str(marker)
                    ),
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
        (out / f"lane{i}.json").exists() and load(out / f"lane{i}.json")["complete"]
        for i in range(2)
    ):
        summarize(bank, out, record)
        print("Complete. Save all private outputs.", flush=True)
    else:
        print("Paused. Save private output files before leaving.", flush=True)


if __name__ == "__main__":
    version, mode, *args = sys.argv[1:]
    record = load(Path(__file__).with_name("record.json"))
    if mode == "lane":
        if torch.cuda.device_count() != 1 or not gpu_matches(
            "T4", torch.cuda.get_device_name(0)
        ):
            raise RuntimeError("Expected one T4 per worker")
        bank, out = map(Path, args[:2])
        execute(bank, out, record, int(args[2]), torch.device("cuda"), float(args[3]))
    else:
        run(version, mode, args[0], int(args[1]), args[2] == "True", record)
