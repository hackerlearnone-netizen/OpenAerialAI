"""Kaggle data and private checkpoint orchestration."""

import csv
import io
import os
import shutil
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
import torchvision
from hl.checkpoint import Pause, check
from hl.data import load, write
from PIL import Image
from renew import LABELS, LANES, model
from renew2 import model as encoder_model
from renew2 import trial
from renew2.data import SOURCES, air, source
from safetensors.torch import load_file

from openaerialai.tracks.prepare import digest

from . import RADIUS, WEIGHTS, predict, score, select, tracks

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
BANK = "vehicle-e2e-data"
RUN = "vehicle-e2e"
SPLITS = {"validation": range(1050, 1170), "test": range(1700, 1860)}


def unique(pattern, optional=False):
    paths = [
        p
        for p in INPUT.rglob(pattern)
        if pattern != "air/fit.json" or p.parent.parent.name != RUN
    ]
    if optional and not paths:
        return None
    if len(paths) != 1:
        raise ValueError(
            f"Expected one private input matching {pattern}, found {len(paths)}"
        )
    return paths[0].parent


def workspace(name, identity, resume):
    root = WORK / name
    if resume and not (root / "identity.json").exists():
        prior = unique(name + "/identity.json")
        if load(prior / "identity.json") != identity:
            raise ValueError("Incompatible output")
        with TemporaryDirectory(dir=WORK) as tmp:
            shutil.copytree(prior, Path(tmp) / name)
            (Path(tmp) / name).rename(root)
    root.mkdir(exist_ok=True)
    if any(root.iterdir()) and (
        not (root / "identity.json").exists()
        or load(root / "identity.json") != identity
    ):
        raise ValueError("Changed inputs or code")
    write(root / "identity.json", identity)
    return root


def prepare(bank, version, deadline):
    cache = bank / "downloads"
    cache.mkdir(exist_ok=True)
    marker = bank / "crops.json"
    if not marker.exists():
        air(bank, cache, deadline)
        write(marker, {p.name: digest(p) for p in bank.glob("air-*")})
    assets = load(marker)
    if any(digest(bank / k) != v for k, v in assets.items()):
        raise ValueError("Changed crops")
    key = next(iter(SOURCES["air"][1]))
    path = source(cache, "air", key, deadline)
    seen = {r["id"] for r in load(bank / "air-train.json")["rows"]}
    with ZipFile(path) as z, ZipFile(bank / "frames.zip", "w") as dest:
        names = sorted(
            n for n in z.namelist() if "/Frames/" in n and n.endswith(".jpg")
        )
        for part, indices in SPLITS.items():
            truth = {}
            current = set()
            for f in indices:
                check(deadline)
                n = names[f]
                dest.writestr(f"{f}.jpg", z.read(n))
                meta = n.replace("/Frames/", "/Annotations/")[:-4] + ".csv"
                rows = []
                for item in csv.DictReader(
                    io.StringIO(z.read(meta).decode("utf-8-sig"))
                ):
                    k = int(item["ID"])
                    x, y = [round(float(item[c])) for c in ("x_img [px]", "y_img [px]")]
                    if 0 <= x < 3840 and 0 <= y < 2100:
                        rows.append({"id": k, "xy": [x, y], "ignore": k in seen})
                        current.add(k)
                if len({r["id"] for r in rows}) != len(rows):
                    raise ValueError("Repeated frame ID")
                truth[str(f)] = rows
            seen.update(current)
            write(bank / (part + ".json"), truth)
    for name in ("frames.zip", "validation.json", "test.json"):
        assets[name] = digest(bank / name)
    write(
        bank / "ready.json",
        {"source": version, "assets": assets, "receipt": load(cache / (key + ".json"))},
    )
    path.unlink(missing_ok=True)


def validate(folder, task):
    meta = load(folder / "fit.json")
    cfg = meta["config"]
    if (
        cfg["task"] != task
        or cfg["initialization"] != "random"
        or (task in LANES and cfg["labels"] != LABELS[task])
    ):
        raise ValueError("Unexpected model " + task)
    sha = digest(folder / "best.safetensors")
    if sha != meta["sha"]:
        raise ValueError("Changed checkpoint " + task)
    return sha


def restore(folder, task, device):
    validate(folder, task)
    net = encoder_model(task) if task == "air" else model(task)
    net.load_state_dict(load_file(str(folder / "best.safetensors")))
    return net.eval().to(device)


def infer(
    bank, out, folder, air_dir, task, part, device, deadline, detector_factory=None
):
    cache = out / "predictions" / task / part
    cache.mkdir(parents=True, exist_ok=True)
    frames = {}
    if detector_factory is None:
        detector = restore(folder, task, device)
    else:
        validate(folder, task)
        detector = detector_factory(task)
        detector.load_state_dict(load_file(str(folder / "best.safetensors")))
        detector = detector.eval().to(device)
    encoder = restore(air_dir, "air", device)
    with ZipFile(bank / "frames.zip") as z:
        for f in SPLITS[part]:
            check(deadline)
            path = cache / f"{f}.json"
            if not path.exists():
                with Image.open(io.BytesIO(z.read(f"{f}.jpg"))) as im:
                    rows = predict(im.convert("RGB"), detector, encoder, device)
                write(path, {"rows": rows})
            frames[f] = load(path)["rows"]
            if len(frames) % 20 == 0:
                print(task, part, len(frames), flush=True)
    return frames


def evaluate(bank, out, folders, air_dir, deadline, detector_factory=None):
    options = {} if detector_factory is None else {"detector_factory": detector_factory}

    def truth(part):
        return {int(k): v for k, v in load(bank / (part + ".json")).items()}

    choice = out / "selection.json"
    if not choice.exists():
        with ThreadPoolExecutor(max_workers=torch.cuda.device_count()) as pool:
            jobs = {
                task: pool.submit(
                    infer,
                    bank,
                    out,
                    folder,
                    air_dir,
                    task,
                    "validation",
                    torch.device("cuda", i % torch.cuda.device_count()),
                    deadline,
                    **options,
                )
                for i, (task, folder) in enumerate(folders.items())
            }
            candidates = {k: j.result() for k, j in jobs.items()}
        best, results = select(truth("validation"), candidates)
        write(choice, {"best": best, "validation": results})
    best = load(choice)["best"]
    task = best["detector"]
    print("Validation winner", best, flush=True)
    frames = infer(
        bank,
        out,
        folders[task],
        air_dir,
        task,
        "test",
        torch.device("cuda", 0),
        deadline,
        **options,
    )
    labels = truth("test")
    report = {}
    for name, w in WEIGHTS.items():
        check(deadline)
        predictions = tracks(frames, best["threshold"], w)
        write(out / (name + ".json"), {"rows": predictions})
        report[name] = score(labels, predictions)
    write(
        out / "summary.json",
        {
            "selection": best,
            "frames": len(frames),
            "center_radius_px": RADIUS,
            "labels": LABELS[task] if detector_factory is None else LABELS["songdo"],
            "test": report,
            "IDF1_delta": report["appearance_motion"]["IDF1"]
            - report["motion"]["IDF1"],
        },
    )
    print(report, flush=True)


def run(version, mode, minutes, resume):
    deadline = time.monotonic() + minutes * 60
    marker = WORK / "pause-vehicle-e2e"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    try:
        if mode == "prepare":
            if torch.cuda.is_available():
                raise ValueError("Select CPU")
            bank = workspace(BANK, {"source": version}, resume)
            if not (bank / "ready.json").exists():
                prepare(bank, version, deadline)
            print("Ready. Save the private CPU output.")
            return
        if not torch.cuda.is_available():
            raise ValueError("Select GPU")
        bank = unique(BANK + "/ready.json")
        data = load(bank / "ready.json")
        if data["source"] != version:
            raise ValueError("Different CPU notebook version")
        folders = {
            t: p for t in LANES if (p := unique(t + "/fit.json", True)) is not None
        }
        if not folders:
            raise ValueError("Attach Renew private songdo or songdo-context output")
        air_dir = unique("air/fit.json", True)
        identity = {
            "source": version,
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "data": digest(bank / "ready.json"),
            "detectors": {k: validate(v, k) for k, v in folders.items()},
            "air": validate(air_dir, "air") if air_dir else "train",
        }
        out = workspace(RUN, identity, resume)
        for name, sha in data["assets"].items():
            check(deadline)
            if digest(bank / name) != sha:
                raise ValueError("Changed data " + name)
        if not air_dir:
            _, files = trial(bank, out, "air", torch.device("cuda", 0), deadline)
            write(out / "weights.json", {"air": files})
            air_dir = out / "air"
        evaluate(bank, out, folders, air_dir, deadline)
        print("Complete. Keep all files private.")
    except Pause:
        print("Paused. Save the full private output and resume with the same inputs.")
