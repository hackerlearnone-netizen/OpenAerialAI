# ruff: noqa: F821
# Appended to the generated budget bootstrap.
import base64
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from google.colab import drive, runtime

WORKER = """
import sys,json,torch,os
from pathlib import Path
from hl.checkpoint import check,Pause
from hl.data import write,load
from openaerialai.tracks.prepare import digest
from renew import prepare
from renew import trial
mode,source,root,tasks,end=sys.argv[1:]
deadline=float(end)
root=Path(root)
tasks=json.loads(tasks)
bank=root/"data"
if mode=="prepare":
    prepare(bank,source,float("inf"),tasks)
else:
    meta=load(bank/"ready.json")
    if meta["source"]!=source or meta["tasks"]!=tasks:raise ValueError("Use matching CPU output")
    out=root/"runs"
    out.mkdir(exist_ok=True)
    identity=dict(source=source,inputs=digest(bank/"ready.json"),torch=str(torch.__version__))
    if (out/"identity.json").exists() and load(out/"identity.json")!=identity:raise ValueError("Changed inputs")
    write(out/"identity.json",identity)
    scores={}
    files={}
    try:
        for name,sha in meta["assets"].items():
            check(deadline)
            if digest(bank/name)!=sha:raise ValueError("Changed "+name)
        for task in tasks:
            check(deadline)
            scores[str(task)],files[str(task)]=trial(bank,out,task,torch.device("cuda"),deadline)
            write(out/"weights.json",files)
            write(out/"progress.json",scores)
        write(out/"summary.json",scores)
        print("Complete. Keep the full private output.")
    except Pause:
        print("Paused. Rerun the same queue.")
"""


def main():
    start = time.monotonic()
    reservation = None
    mounted = False
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    try:
        if REVIEWED is not True:
            raise ValueError("Review all selected sources first.")
        if (
            not TASKS
            or len(set(TASKS)) != len(TASKS)
            or not set(TASKS) <= {"worldcover", "hit", "parking", "songdo"}
        ):
            raise ValueError("Invalid tasks")
        if TRAIN:
            if not any(k in gpu for k in ("L4", "A100")):
                raise ValueError("Select L4 or A100")
            if (
                not isinstance(CU_PER_HOUR, (float, int))
                or not 0 < CU_PER_HOUR < 1000
                or not 5 <= MINUTES <= 180
            ):
                raise ValueError("Set current GPU rate and duration")
        elif gpu:
            raise ValueError("Prepare on CPU")
        drive.mount("/content/drive")
        mounted = True
        base = Path("/content/drive/MyDrive/OpenAerialAI/sensors-next")
        key = "-".join(map(str, TASKS))
        root = base / "renew-v1" / key
        root.mkdir(parents=True, exist_ok=True)
        budget = base / "budget.json"
        deadline = 0
        if TRAIN:
            if not (root / "data/ready.json").exists():
                raise ValueError("Finish CPU preparation first")
            reservation, deadline = reserve_budget(
                budget, key, gpu, CU_PER_HOUR, start, MINUTES, time.monotonic()
            )
            deadline -= 90
        raw = base64.b64decode(PAYLOAD, validate=True)
        if hashlib.sha256(raw).hexdigest() != SOURCE:
            raise ValueError("Damaged payload")
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "source.zip"
            archive.write_bytes(raw)
            marker = Path(tmp) / "pause"
            if not TRAIN and "worldcover" in TASKS:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "-q", "rasterio"]
                )
            cmd = [
                sys.executable,
                "-u",
                "-c",
                WORKER,
                "train" if TRAIN else "prepare",
                SOURCE,
                str(root),
                json.dumps(TASKS),
                str(deadline),
            ]
            proc = subprocess.Popen(
                cmd,
                env=dict(os.environ, PYTHONPATH=str(archive), HL_PAUSE=str(marker)),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )

            def wait():
                for line in proc.stdout:
                    print(line, end="", flush=True)
                return proc.wait()

            try:
                rc = wait()
            except KeyboardInterrupt:
                if TRAIN:
                    marker.touch()
                else:
                    proc.terminate()
                rc = wait()
                if not TRAIN:
                    return
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if rc:
                raise RuntimeError("Worker error, see traceback above")
    finally:
        try:
            if reservation:
                settle_budget(budget, reservation, time.monotonic() - start)
            if mounted:
                drive.flush_and_unmount()
        finally:
            if TRAIN and gpu:
                runtime.unassign()


main()
