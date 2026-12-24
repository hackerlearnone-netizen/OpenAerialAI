"""Standard-library helpers embedded in both Flagship notebooks."""

import json
import subprocess
import traceback
from collections import deque
from datetime import UTC, datetime
from uuid import uuid4


def check_rgb_inputs(root):
    folder = root / "studies-v2/public"
    ready = root / "torchgeo-eurosat-ready.json"
    manifest = folder / "ucmerced.flagship.json"
    required = [
        ready,
        manifest,
        root / "published-official.json",
        root / "hl-v1/data/large/model.safetensors",
        *(
            folder / f"ucmerced_{part}.safetensors"
            for part in ("train", "validation", "test")
        ),
    ]
    missing = [str(p) for p in required if not p.is_file() or not p.stat().st_size]
    if missing:
        raise FileNotFoundError(
            "Incomplete TorchGeo inputs. Check DRIVE_ROOT and Drive sync, then resume "
            "torchgeo CPU preparation if needed. Missing or empty: "
            + ", ".join(missing)
        )
    for path in (ready, manifest, root / "published-official.json"):
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise ValueError(f"Invalid JSON in {path}") from error
        if path == ready and info.get("version") != "0.5.0":
            raise ValueError(f"Expected geo-eval-harness 0.5.0 in {ready}")
        if path == manifest and info.get("counts") != [1260, 420, 420]:
            raise ValueError(f"Unexpected UC Merced split counts in {manifest}")
    print("TorchGeo and UC Merced inputs present", flush=True)


def run_logged(command, env, scratch, pause, log):
    tail = deque(maxlen=40)
    with subprocess.Popen(
        command,
        env=env,
        cwd=scratch,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as child:
        while True:
            try:
                for line in child.stdout:
                    tail.append(line)
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                status = child.wait()
                break
            except KeyboardInterrupt:
                pause.touch()
                print("Waiting for the worker to checkpoint and exit.", flush=True)
    log.write(f"Worker exit {status}\n")
    if status == 75:
        print("Paused. Resume with the same notebook and settings.", flush=True)
    elif status:
        raise RuntimeError(
            f"Flagship worker exited {status}. Log: {log.name}\n" + "".join(tail)
        )


def launch_logged(root, track, stage, run_id, execute):
    folder = root / "logs" / track
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = folder / f"{stage}-{stamp}-{uuid4().hex[:8]}.log"
    print("Private log:", path, flush=True)
    with path.open("x", encoding="utf-8") as log:
        print(stage, track, run_id, file=log, flush=True)
        try:
            if track == "torchgeo" and stage == "evaluate":
                check_rgb_inputs(root)
            execute(log)
        except Exception:
            traceback.print_exc(file=log)
            raise
