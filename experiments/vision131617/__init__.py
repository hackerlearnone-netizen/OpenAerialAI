"""Matched VisDrone training, cross-dataset scoring and sliding-window inference."""

import shutil

from hl.checkpoint import Pause, check
from hl.data import load, write
from maps.data import WEIGHTS
from safetensors.torch import load_file
from vision3 import ap50, get, verify
from vision1012 import fit, predict
from vision1012.detection import curve

from openaerialai.tracks.prepare import digest

from .model import Detector, detect

KINDS = ("fcos", "context")


def prepare(bank, source, deadline, train, external):
    a, b = [load(p / "ready.json") for p in (train, external)]
    clips = b["splits"]["test"]
    if len(set(clips)) != 9 or len(clips) != 9 or not all(c.isalnum() for c in clips):
        raise ValueError("Expected nine Vision59 UAVDT clips")
    assets = {}
    base, sha = WEIGHTS["det"]
    if a["assets"][base] != sha:
        raise ValueError("Wrong COCO weights")
    for root, manifest, keys in [
        (train, a, ["drone-train", "drone-validation", "drone-test"]),
        (external, b, ["full-" + c for c in clips]),
    ]:
        names = [key + suffix for key in keys for suffix in (".json", ".safetensors")]
        if root == train:
            names.append(base)
        for name in names:
            check(deadline)
            expected = manifest["assets"][name]
            path = bank / name
            if not path.exists() or digest(path) != expected:
                tmp = bank / (name + ".tmp")
                shutil.copyfile(root / name, tmp)
                if digest(tmp) != expected:
                    raise ValueError("Changed input " + name)
                tmp.replace(path)
            assets[name] = expected
        for key in keys:
            info = load(bank / (key + ".json"))
            if not info["rows"] or info["sha"] != assets[key + ".safetensors"]:
                raise ValueError("Wrong metadata " + key)
            print(key, len(info["rows"]), flush=True)
    write(bank / "ready.json", {"source": source, "assets": assets, "clips": clips})
    print("Ready. Save private files.", flush=True)


def vehicles(row):
    ids = [i for i, label in enumerate(row["labels"]) if label in (4, 5, 6, 9)]
    return {
        "labels": [1] * len(ids),
        "scores": [row["scores"][i] for i in ids],
        "boxes": [row["boxes"][i] for i in ids],
    }


def external(bank, folder, net, device, deadline, tiles):
    folder.mkdir(exist_ok=True)
    truth = []
    pred = []
    hashes = {}
    for clip in load(bank / "ready.json")["clips"]:
        check(deadline)
        stem = "full-" + clip
        rows = load(bank / (stem + ".json"))["rows"]
        frames = None
        for i in range(0, len(rows), 16):
            check(deadline)
            path = folder / f"{clip}-{i}.json"
            if not path.exists():
                if frames is None:
                    frames = load_file(str(bank / (stem + ".safetensors")))["x"]
                    if len(frames) != len(rows):
                        raise ValueError("Misaligned UAVDT frames")
                write(
                    path,
                    [
                        detect(net, frame, device, tiles, lambda: check(deadline))
                        for frame in frames[i : i + 16]
                    ],
                )
            hashes[path.name] = digest(path)
            for row, d in zip(rows[i : i + 16], load(path), strict=True):
                truth.append(
                    {"boxes": [[1, x, y, x + w, y + h] for _, x, y, w, h in row["gt"]]}
                )
                pred.append(vehicles(d))
        del frames
        print(folder.name, clip, len(pred), flush=True)
    result = {
        "frames": len(pred),
        "vehicle_AP50": ap50(truth, pred, False)["mean"],
        "at_030": curve(truth, pred)[0.3],
    }
    if any((r - l) * (b - t) < 1024 for row in truth for _, l, t, r, b in row["boxes"]):
        result["small_vehicle_AP50"] = ap50(truth, pred, True)["mean"]
    write(folder / "result.json", {"metrics": result, "files": hashes})


def jobs(bank, out, kind, device, deadline):
    folder = out / f"13-{kind}"
    check(deadline)
    net = fit(bank, folder, kind, device, deadline, None, factory=Detector).eval()
    if not (folder / "result.json").exists():
        data = get(bank, "drone", "test")
        boxes = predict(net, data, folder / "test-full", "full", device, deadline)
        path = folder / "boxes.json"
        write(path, boxes)
        test = {
            "AP50": ap50(data["rows"], boxes, False),
            "small_AP50": ap50(data["rows"], boxes, True),
        }
        write(
            folder / "result.json",
            {"test": test, "prediction": path.name, "sha": digest(path)},
        )
        del data
    verify(folder)
    for stage in (16, 17):
        target = out / f"{stage}-{kind}"
        if not (target / "result.json").exists():
            external(bank, target, net, device, deadline, stage == 17)


def execute(bank, out, lane, device, deadline):
    complete = False
    try:
        jobs(bank, out, KINDS[lane], device, deadline)
        complete = True
    except Pause:
        pass
    write(out / f"lane{lane}.json", {"complete": complete})


def summarize(out):
    summary = {}
    weights = {}
    models = {}
    for kind in KINDS:
        folder = out / f"13-{kind}"
        record, files = verify(folder)
        weights[folder.name] = files
        fit_record = load(folder / "fit.json")
        models[folder.name] = {
            "path": folder.name + "/best.safetensors",
            "sha256": files["best.safetensors"],
            "task": "detection",
            "validation": fit_record["score"],
            "metric": "Vision3 small_AP50",
            "epoch": fit_record["epoch"],
            "files": files,
        }
        summary[folder.name] = record["test"]
        for stage in (16, 17):
            target = out / f"{stage}-{kind}"
            report = load(target / "result.json")
            for name, sha in report["files"].items():
                if digest(target / name) != sha:
                    raise ValueError("Modified predictions")
            summary[target.name] = report["metrics"]
    write(out / "summary.json", summary)
    write(out / "weights.json", weights)
    write(
        out / "registry-v2.json",
        {"schema": 2, "private": True, "models": models, "bundle": None},
    )
