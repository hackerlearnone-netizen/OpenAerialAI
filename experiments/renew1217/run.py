import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import renew
import torch
import torchvision
from hl.checkpoint import Pause, check
from hl.data import load, write
from vehicle_e2e import run as e2e

from openaerialai.tracks.prepare import digest

from . import RECIPES, train
from .router import external, route
from .video import tracking


def inputs():
    banks = {
        k: e2e.unique(v + "/ready.json")
        for k, v in {
            "songdo": "renew-data",
            "parking": "renew711-data",
            "hit": "renew1217-data",
            "video": "vehicle-e2e-data",
        }.items()
    }
    paths = {
        n: e2e.unique(folder + "/" + n + "/fit.json") / "best.safetensors"
        for n, folder in {
            "small": "renew711",
            "people": "renew711",
            "joint": "renew711",
            "pyramid": "renew36",
            "air": "vehicle-e2e",
        }.items()
    }
    return banks, paths


def worker(lane, out, deadline):
    banks, paths = inputs()
    for name in [("tiny13", "truck14"), ("person12", "shared16")][lane]:
        check(deadline)
        print("Training", name, flush=True)
        train(name, banks, paths, out, torch.device("cuda:0"), deadline)
    if lane == 1:
        write(
            out / "hit.json",
            external(banks, paths, out, torch.device("cuda:0"), deadline),
        )
    else:
        folder = out / "tracking"
        folder.mkdir(exist_ok=True)
        write(
            out / "video.json",
            tracking(banks["video"], folder, paths, torch.device("cuda:0"), deadline),
        )


def run(source, minutes, resume):
    deadline = time.monotonic() + minutes * 60
    marker = e2e.WORK / "pause-renew1217"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    if torch.cuda.device_count() != 2 or not all(
        "T4" in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise RuntimeError("Select dual T4")
    banks, paths = inputs()
    print("Checking input hashes", flush=True)
    for k, p in paths.items():
        if digest(p) != load(p.parent / "fit.json")["sha"]:
            raise ValueError(k)
    for k, b in banks.items():
        for name, sha in load(b / "ready.json")["assets"].items():
            if digest(b / name) != sha:
                raise ValueError(name)
    identity = {
        "source": source,
        "torch": str(torch.__version__),
        "vision": str(torchvision.__version__),
        "parents": {n: digest(p) for n, p in paths.items()},
        "banks": {n: digest(p / "ready.json") for n, p in banks.items()},
    }
    out = e2e.workspace("renew1217", identity, resume)

    def launch(i):
        rc = subprocess.run(
            [sys.executable, "-m", "renew1217.run", str(i), str(out), str(deadline)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
            start_new_session=True,
            check=False,
        ).returncode
        if rc not in (0, 75):
            marker.touch()
        return rc

    with ThreadPoolExecutor(2) as pool:
        codes = list(pool.map(launch, range(2)))
    if any(c not in (0, 75) for c in codes):
        raise RuntimeError(str(codes))
    if 75 in codes:
        raise Pause()
    reports, files = {}, {}
    for name in RECIPES:
        reports[name], files[name] = renew.verify(out / name)
    write(out / "weights.json", files)
    routing = route(banks, paths, out, torch.device("cuda:0"), deadline)
    write(
        out / "summary.json",
        {
            "training": reports,
            "external_hit_car": load(out / "hit.json"),
            "video": load(out / "video.json"),
            "routing": routing,
        },
    )
    print("Complete. Keep all outputs private.", flush=True)


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
    except Pause:
        sys.exit(75)
