"""Private Vision14,15,18,19. Two independent lanes with validation-only selection."""

import shutil

import torch
from hl.checkpoint import Pause, check
from hl.data import load, write
from maps.data import WEIGHTS
from safetensors.torch import load_file
from torchvision.ops import batched_nms
from vision3 import get, verify
from vision1012 import fit, predict
from vision1012.detection import Detector, curve
from vision131617 import external
from vision131617.model import Detector as AnchorFree

from openaerialai.tracks.prepare import digest

from .policy import calibrate, report

REFS = ("11-faster", "13-fcos", "13-context")


def prepare(bank, source, deadline, data, earlier, later, pinned):
    manifest = load(data / "ready.json")
    assets = {}

    def stage(path, name, sha):
        check(deadline)
        dst = bank / name
        if not dst.exists() or digest(dst) != sha:
            tmp = bank / (name + ".part")
            shutil.copyfile(path, tmp)
            if digest(tmp) != sha:
                raise ValueError("Mismatched input " + name)
            tmp.replace(dst)
        assets[name] = sha

    clips = manifest["clips"]
    if len(set(clips)) != 9 or not all(c.isalnum() for c in clips):
        raise ValueError("Unexpected clips")
    for stem in [
        "drone-train",
        "drone-validation",
        "drone-test",
        *["full-" + c for c in clips],
    ]:
        for suffix in (".json", ".safetensors"):
            key = stem + suffix
            stage(data / key, key, manifest["assets"][key])
    name, sha = WEIGHTS["det"]
    stage(data / name, name, sha)
    for ref in REFS:
        root = earlier if ref.startswith("11") else later
        if load(root / "weights.json")[ref]["best.safetensors"] != pinned[ref]:
            raise ValueError("Attach original completed outputs")
        stage(root / ref / "best.safetensors", ref + ".safetensors", pinned[ref])
    write(bank / "ready.json", {"source": source, "assets": assets, "clips": clips})
    print("Ready. Save entire private output.", flush=True)


def load_net(bank, ref, device):
    model = (Detector if ref.startswith("11") else AnchorFree)(bank, ref.split("-")[1])
    model.load_state_dict(load_file(str(bank / (ref + ".safetensors"))))
    return model.eval().to(device)


class Ensemble(torch.nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    def forward(self, x):
        outputs = []
        for rows in zip(*(net(x) for net in self.nets), strict=True):
            merged = {
                k: torch.cat([r[k] for r in rows])
                for k in ("boxes", "scores", "labels")
            }
            ids = batched_nms(merged["boxes"], merged["scores"], merged["labels"], 0.5)[
                :100
            ]
            outputs.append({k: v[ids] for k, v in merged.items()})
        return outputs


def mine(rows, boxes):
    values = [
        curve([gt], [d])[0.3]["fp_per_tile"] for gt, d in zip(rows, boxes, strict=True)
    ]
    return sorted((i for i, v in enumerate(values) if v > 0), key=lambda i: -values[i])[
        : len(rows) // 4
    ]


def score(bank, out, key, net, device, deadline):
    folder = out / key
    folder.mkdir(exist_ok=True)
    if (folder / "metrics.json").exists():
        return
    val = get(bank, "drone", "validation")
    boxes = predict(net, val, folder / "validation", "full", device, deadline)
    policy = calibrate(val["rows"], boxes)
    validation = report(val["rows"], boxes, policy)
    write(folder / "policy.json", {"thresholds": policy, "validation": validation})
    del val
    check(deadline)
    test = get(bank, "drone", "test")
    boxes = predict(net, test, folder / "test", "full", device, deadline)
    metrics = report(test["rows"], boxes, policy)
    if key == "15-faster":
        write(folder / "boxes.json", boxes)
        write(
            folder / "result.json",
            {
                "test": metrics,
                "prediction": "boxes.json",
                "sha": digest(folder / "boxes.json"),
            },
        )
    write(folder / "metrics.json", metrics)


def jobs(bank, out, lane, device, deadline):
    check(deadline)
    if lane == 0:
        fast = load_net(bank, REFS[0], device)
        score(bank, out, "18-baseline", fast, device, deadline)
        for mode in ("full", "tiles"):
            folder = out / ("19-" + mode)
            if not (folder / "result.json").exists():
                external(bank, folder, fast, device, deadline, mode == "tiles")
        check(deadline)
        mixed = Ensemble([fast, *[load_net(bank, r, device) for r in REFS[1:]]])
        score(bank, out, "14-ensemble", mixed, device, deadline)
    else:
        path = out / "hard.json"
        if not path.exists():
            net = load_net(bank, REFS[0], device)
            data = get(bank, "drone", "train")
            boxes = predict(net, data, out / "mining", "full", device, deadline)
            indices = mine(data["rows"], boxes)
            if not indices:
                raise ValueError("No hard training examples")
            write(path, indices)
            del net, data, boxes
        net = fit(
            bank,
            out / "15-faster",
            "faster",
            device,
            deadline,
            bank / "11-faster.safetensors",
            extra_indices=load(path),
        )
        score(bank, out, "15-faster", net, device, deadline)
        verify(out / "15-faster")


def execute(bank, out, lane, device, deadline):
    try:
        jobs(bank, out, lane, device, deadline)
    except Pause:
        write(out / f"lane{lane}.json", {"complete": False})
        return
    write(out / f"lane{lane}.json", {"complete": True})


def summarize(out):
    _, files = verify(out / "15-faster")
    write(out / "weights.json", {"15-faster": files})
    keys = ["18-baseline", "14-ensemble", "15-faster"]
    summary = {k: load(out / k / "metrics.json") for k in keys}
    policies = {k: load(out / k / "policy.json") for k in keys}
    selected = max(keys, key=lambda k: policies[k]["validation"]["calibrated"]["f1"])
    write(
        out / "route.json",
        {
            "model": selected,
            "thresholds": policies[selected]["thresholds"],
            "parents": REFS,
            "checkpoint": files["best.safetensors"],
        },
    )
    summary["validation_choice"] = selected
    for mode in ("full", "tiles"):
        folder = out / ("19-" + mode)
        data = load(folder / "result.json")
        for name, sha in data["files"].items():
            if digest(folder / name) != sha:
                raise ValueError("Modified predictions")
        summary[folder.name] = data["metrics"]
    write(out / "summary.json", summary)
