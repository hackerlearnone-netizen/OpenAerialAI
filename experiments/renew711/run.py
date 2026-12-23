"""Private, resumable Kaggle orchestration."""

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

from . import TASKS, train, transfer
from .policy import MODES, fusion, lighting, registry, tracking

DATA = {
    "songdo": "renew-data",
    "parking": "renew711-data",
    "urban": "renew2-data",
    "video": "vehicle-e2e-data",
}
PARENTS = {
    "dense": ("renew36", "songdo"),
    "pyramid": ("renew36", "songdo"),
    "air": ("vehicle-e2e", "video"),
    **{k: ("renew2-kaggle", "urban") for k in MODES},
}


def inputs():
    banks = {k: e2e.unique(v + "/ready.json") for k, v in DATA.items()}
    parents = {
        k: e2e.unique(f"{root}/{k}/fit.json") / "best.safetensors"
        for k, (root, _) in PARENTS.items()
    }
    return banks, parents


def validate(source, banks, parents, deadline):
    if load(banks["parking"] / "ready.json")["source"] != source:
        raise ValueError("Use matching Renew7–11 CPU preparation")
    hashes = {k: digest(p / "ready.json") for k, p in banks.items()}
    for key, p in parents.items():
        info = load(p.parent / "fit.json")
        if (
            info["config"]["task"] != key
            or info["config"]["data"] != hashes[PARENTS[key][1]]
            or digest(p) != info["sha"]
        ):
            raise ValueError("Changed input " + key)
    for key, p in banks.items():
        for file, sha in load(p / "ready.json")["assets"].items():
            if key == "urban" and not file.startswith("urban-"):
                continue
            check(deadline)
            if digest(p / file) != sha:
                raise ValueError("Invalid input " + file)
    return {
        "source": source,
        "data": hashes,
        "parents": {k: digest(p) for k, p in parents.items()},
        "torch": str(torch.__version__),
        "vision": str(torchvision.__version__),
    }


def worker(lane, out, deadline):
    banks, weights = inputs()
    device = torch.device("cuda", 0)
    for task in (("small",), ("people", "joint"))[lane]:
        check(deadline)
        train(banks, out, task, weights[TASKS[task][0]], device, deadline)
    if lane == 0:
        check(deadline)
        result = fusion(banks["urban"], weights, out, device, deadline)
        write(out / "renew11.json", result)
        print("Renew11 selected", result["chosen"], flush=True)
    else:
        check(deadline)
        weights["people"] = out / "people/best.safetensors"
        if not (out / "transfer.json").exists():
            write(
                out / "transfer.json", transfer(banks, out, weights, device, deadline)
            )


def execute(out, banks, weights, deadline, marker):
    def lane(i):
        rc = subprocess.run(
            [sys.executable, "-m", "renew711.run", str(i), str(out), str(deadline)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
            start_new_session=True,
            check=False,
        ).returncode
        if rc not in (0, 75):
            marker.touch()
        return rc

    with ThreadPoolExecutor(2) as pool:
        codes = list(pool.map(lane, range(2)))
    if any(c not in (0, 75) for c in codes):
        raise RuntimeError(f"Training failed {codes}. Check preceding traceback.")
    if 75 in codes:
        raise Pause()
    results, files = {}, {}
    for task in TASKS:
        results[task], files[task] = renew.verify(out / task)
        weights[task] = out / task / "best.safetensors"
    write(out / "weights.json", files)
    track = out / "tracking"
    track.mkdir(exist_ok=True)
    video = tracking(banks["video"], track, weights, "cuda:0", deadline)
    fusion_report = load(out / "renew11.json")
    scores = {}
    for key in ("dense", "pyramid", "small"):
        folder = weights[key].parent
        epoch = load(folder / "fit.json")["epoch"]
        record = load(folder / f"epoch-{epoch:02d}.json")
        if record["sha"] != digest(weights[key]):
            raise ValueError("Winner mismatch")
        metrics = record["validation"]
        if key == "small":
            metrics = metrics["domains"]["songdo"]
        scores[key] = {
            "AP50": metrics["AP50"],
            "motorcycle": metrics["classes"]["motorcycle"],
        }
    router = registry(
        weights, scores, fusion_report["chosen"], video["validation"]["winner"]
    )
    light = lighting(
        banks["songdo"], out, weights, router["routes"]["songdo"], "cuda:0", deadline
    )
    router["lighting"] = light["policy"]
    write(out / "router-v12.json", router)
    write(
        out / "summary.json",
        {
            "training": results,
            "cross_domain": load(out / "transfer.json"),
            "paired": fusion_report,
            "video": video,
            "routes": router["routes"],
            "lighting": light,
        },
    )
    print("Complete. Keep all outputs private.", flush=True)


def run(version, mode, minutes, resume):
    deadline = time.monotonic() + 60 * minutes
    marker = e2e.WORK / "pause-renew711"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    try:
        if mode == "prepare":
            if torch.cuda.is_available():
                raise ValueError("Use CPU")
            bank = e2e.workspace("renew711-data", {"version": version}, resume)
            renew.prepare(bank, version, deadline, ("parking",))
            return
        if torch.cuda.device_count() != 2 or any(
            "T4" not in torch.cuda.get_device_name(i) for i in range(2)
        ):
            raise ValueError("Use T4 x2")
        banks, weights = inputs()
        print("Verifying private inputs", flush=True)
        identity = validate(version, banks, weights, deadline)
        out = e2e.workspace("renew711", identity, resume)
        execute(out, banks, weights, deadline, marker)
    except Pause:
        print(
            "Paused. Save the complete private output. If no run folder exists yet rerun unchanged.",
            flush=True,
        )


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
    except Pause:
        sys.exit(75)
