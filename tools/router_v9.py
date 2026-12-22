"""Route named scenes to compatible private sensor and vision experts."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import model_registry_v2 as registry
    from . import router_v6 as v6
else:
    import model_registry_v2 as registry
    import router_v6 as v6

# A declared layout is required even when the shape looks familiar.
LAYOUTS = {
    "R,G,B": ("land", "detection"),
    "R1,G1,B1,R2,G2,B2": ("change",),
    "VV,VH,B4,B3,B2,B8": ("fusion",),
}


def plan(streams, index):
    if index.get("schema") != 2 or index.get("private") is not True:
        raise ValueError("Expected a private V2 registry")
    sensor = []
    jobs = []
    seen = set()
    for item in streams:
        channels = item["channels"]
        if channels not in LAYOUTS:
            sensor.append(item)
            continue
        x = np.asarray(item["x"])
        ids = item["ids"]
        if (
            x.ndim != 4
            or x.shape[1] != len(channels.split(","))
            or min(x.shape) < 1
            or len(x) != len(ids)
        ):
            raise ValueError("Expected NCHW with one ID per row")
        if not all(isinstance(i, str) and i.strip() for i in ids) or len(
            set(ids)
        ) != len(ids):
            raise ValueError("Invalid scene IDs")
        if channels != "R,G,B" and (
            item.get("aligned") is not True or x.shape[2:] != (512, 512)
        ):
            raise ValueError("Paired inputs require aligned Vision3 grids")
        if channels.startswith("VV"):
            if (
                x.dtype.kind != "f"
                or not np.isfinite(x).all()
                or x.min() < 0
                or x.max() > 1
            ):
                raise ValueError("Expected normalized Vision3 flood data")
        elif x.dtype != np.uint8:
            raise ValueError("Expected RGB bytes")
        options = LAYOUTS[channels]
        requested = item.get("tasks", options)
        if not requested or not set(requested) <= set(options):
            raise ValueError("Incompatible vision task")
        for task in requested:
            candidates = (
                registry.detectors(index)
                if task == "detection"
                else [k for k, v in index["models"].items() if v["task"] == task]
            )
            if not candidates:
                if "tasks" in item or len(options) == 1:
                    raise ValueError("No verified model for " + task)
                continue
            for i, key in enumerate(ids):
                if (task, key) in seen:
                    raise ValueError("Duplicate scene task")
                seen.add((task, key))
                jobs.append((key, task, candidates[0], x[i]))
        if any(not any((t, key) in seen for t in options) for key in ids):
            raise ValueError("No available RGB expert")
    if sensor:
        for item in sensor:
            task = v6.route(item["x"], item["channels"], item.get("source"))["task"]
            if item.get("tasks", [task]) != [task]:
                raise ValueError("Incompatible sensor task")
        v6.prepare(sensor)
    if not jobs and not sensor:
        raise ValueError("Empty request")
    return sensor, jobs


def vision_predictor(bank, index):
    import torch
    from hl.data import LAND
    from maps.data import OBJECTS
    from maps.models import build
    from safetensors.torch import load_file
    from vision3.models import Paired
    from vision1012.detection import Detector as Earlier
    from vision131617.model import Detector, detect, starts

    from openaerialai.tracks.common import restore

    nets = {}

    @torch.inference_mode()
    def call(ref, x):
        row = index["models"][ref]
        task = row["task"]
        if ref not in nets:
            registry.verify(Path(row["path"]), row["sha256"])
            state = load_file(row["path"])
            if task == "land":
                net = build("land", bank)
                restore(net, state)
            else:
                if task == "detection":
                    stage, kind = ref.split("-")
                    net = (Detector if stage == "13" else Earlier)(bank, kind)
                else:
                    net = Paired(ref.split("/")[1])
                net.load_state_dict(state)
            nets[ref] = net.eval()
        net = nets[ref]
        image = torch.from_numpy(np.ascontiguousarray(x))
        if task == "detection":
            tiled = max(image.shape[1:]) > 768
            d = detect(net, image, "cpu", tiled)
            return dict(d, classes=OBJECTS, label_offset=1, tiled=tiled)
        if task == "land":
            h, w = image.shape[-2:]
            mask = np.empty((h, w), dtype=np.uint8)
            for y in starts(h, 320, 320):
                for left in starts(w, 320, 320):
                    tile = image[:, y : y + 320, left : left + 320]
                    a, b = tile.shape[-2:]
                    padded = torch.nn.functional.pad(tile, (0, 320 - b, 0, 320 - a))
                    mask[y : y + a, left : left + b] = (
                        net(padded[None])[0, :, :a, :b].argmax(0).numpy()
                    )
            return {
                "mask": mask,
                "classes": LAND,
                "area_fraction": (
                    np.bincount(mask.ravel(), minlength=len(LAND)) / mask.size
                ).tolist(),
            }
        scores = net(image[None].float() / (255 if task == "change" else 1)).softmax(1)[
            0, 1
        ]
        return {
            "mask": (scores > 0.5).byte().numpy(),
            "positive_fraction": float((scores > 0.5).float().mean()),
        }

    return call


def run(streams, index, *, bank=None, workers=1, predict=None, vision=None):
    sensor, jobs = plan(streams, index)
    scenes = {}
    if sensor:
        if predict is None:
            predict = v6.cpu_predictor(index["bundle"])

        def checked(ref, x):
            row = index["models"][ref]
            if (
                row["sha256"]
                != v6.read(v6.RELEASE / "manifest.json")["models"][ref]["sha256"]
            ):
                raise ValueError("Mismatched sensor reference")
            return predict(ref, x)

        for task, result in v6.run(sensor, checked, workers=workers)[
            "families"
        ].items():
            for key, row in result["rows"].items():
                scenes.setdefault(key, {})[task] = dict(
                    row, labels=result["labels"], source=result["source"]
                )
    if jobs and vision is None:
        vision = vision_predictor(bank, index)
    for key, task, ref, image in jobs:
        scenes.setdefault(key, {})[task] = dict(vision(ref, image), expert=ref)
    return scenes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument(
        "--registry", type=Path, default=Path("artifacts/registry-v2.json")
    )
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    streams = v6.read(args.request)["streams"]
    for item in streams:
        item["x"] = np.load(args.request.parent / item["path"], allow_pickle=False)
    index = v6.read(args.registry)
    for row in index["models"].values():
        row["path"] = str(args.registry.parent / row["path"])
    results = run(streams, index, bank=args.bank)
    args.out.mkdir(parents=True, exist_ok=False)
    for i, scene in enumerate(results.values()):
        for task, row in scene.items():
            if "mask" in row:
                name = f"{i}-{task}.npy"
                np.save(args.out / name, row.pop("mask"))
                row["mask_file"] = name
    (args.out / "scenes.json").write_text(json.dumps(results, allow_nan=False))
