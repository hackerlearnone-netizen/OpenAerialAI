"""Use validation-selected detection recipes and per-class cutoffs with Router V9 sensors."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import router_v9 as v9
else:
    import router_v9 as v9


def choose(route, height, width):
    if min(height, width) <= 0:
        raise ValueError("Invalid frame")
    # No validation evidence for upsampling tiny input crops via extra windowing.
    return route["model"], max(height, width) > 768


def run(streams, index, bank, **kwargs):
    if index["schema"] != 3 or index["publish"] is not False:
        raise ValueError("Private registry required")
    sub = dict(index, schema=2)
    _, jobs = v9.plan(streams, sub)
    if not jobs:
        return v9.run(streams, sub, **kwargs)
    import torch
    from maps.data import OBJECTS
    from safetensors.torch import load_file
    from vision1012.detection import Detector as Faster
    from vision131617.model import Detector, detect
    from visionnext import Ensemble
    from visionnext.policy import apply

    legacy = v9.vision_predictor(bank, sub)
    route = index["route"]
    cache = {}

    def load(key):
        rec = index["models"][key]
        path = Path(rec["path"])
        v9.registry.verify(path, rec["sha256"])
        net = (Detector if key.startswith("13-") else Faster)(bank, key.split("-")[1])
        net.load_state_dict(load_file(str(path)))
        return net.eval()

    def call(key, x):
        if index["models"][key]["task"] != "detection":
            return legacy(key, x)
        model, tiled = choose(route, *x.shape[-2:])
        if model not in cache:
            cache[model] = (
                Ensemble([load(ref) for ref in route["parents"]]).eval()
                if model == "14-ensemble"
                else load("11-faster" if model == "18-baseline" else model)
            )
        raw = detect(
            cache[model], torch.from_numpy(np.ascontiguousarray(x)), "cpu", tiled
        )
        return dict(
            apply([raw], route["thresholds"])[0],
            classes=OBJECTS,
            label_offset=1,
            tiled=tiled,
        )

    scenes = v9.run(streams, sub, vision=call, **kwargs)
    for scene in scenes.values():
        if "detection" in scene:
            scene["detection"]["expert"] = route["model"]
    return scenes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    streams = v9.v6.read(args.request)["streams"]
    for item in streams:
        item["x"] = np.load(args.request.parent / item["path"], allow_pickle=False)
    result = run(streams, v9.v6.read(Path("artifacts/registry-v3.json")), args.bank)
    args.out.mkdir(parents=True, exist_ok=False)
    for i, scene in enumerate(result.values()):
        for task, row in scene.items():
            if "mask" in row:
                name = f"{i}-{task}.npy"
                np.save(args.out / name, row.pop("mask"))
                row["mask_file"] = name
    (args.out / "scenes.json").write_text(json.dumps(result, allow_nan=False))
