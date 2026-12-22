"""Build a private, hash-verified inventory without copying weights."""

import argparse
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import route_prepared as rp
else:
    import route_prepared as rp

RESULTS = rp.ROOT / "results"
DETECTORS = {
    "10-faster",
    "10-retina",
    "11-faster",
    "11-retina",
    "13-fcos",
    "13-context",
}


def verify(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError("Changed checkpoint " + str(path))


def build(bundle=None, vision=(), land=None, base=None):
    records = {}
    history = rp.read(RESULTS / "model_registry.json")["models"]

    def add(key, path, sha, task, **fields):
        if key in records:
            raise ValueError("Duplicate model " + key)
        verify(path, sha)
        records[key] = dict(path=str(path.resolve()), sha256=sha, task=task, **fields)

    if bundle:
        catalog = rp.read(rp.RELEASE / "manifest.json")["models"]
        for task, (_, metric, channels) in rp.PROTOCOLS.items():
            for rank, choice in enumerate(rp.shortlist(task, catalog)):
                ref = choice["reference"]
                r = catalog[ref]
                add(
                    ref,
                    bundle / r["file"],
                    r["sha256"],
                    task,
                    rank=rank,
                    channels=channels,
                    source=r["source"],
                    shape=r["shape"],
                    metric=metric,
                    validation=choice["validation"],
                )
    for root in vision:
        for key, files in rp.read(root / "weights.json").items():
            if key not in DETECTORS:
                raise ValueError("Unsupported detector " + key)
            folder = root / key
            fit = rp.read(folder / "fit.json")
            if (
                fit["sha"] != files["best.safetensors"]
                or fit["config"]["kind"] != key.split("-")[1]
            ):
                raise ValueError("Inconsistent fit")
            score = fit["score"]
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Bad validation")
            epoch = fit["epoch"]
            expected = {
                f"epoch-{i:02d}.safetensors"
                for i in range(1, fit["config"]["epochs"] + 1)
            }
            if set(files) != expected | {"best.safetensors"}:
                raise ValueError("Incomplete snapshots")
            for name in expected:
                verify(folder / name, files[name])
            selected = rp.read(folder / f"epoch-{epoch:02d}.json")
            if (
                selected["sha"] != files[f"epoch-{epoch:02d}.safetensors"]
                or selected["validation"]["small_AP50"]["mean"] != score
            ):
                raise ValueError("Wrong validation record")
            add(
                key,
                folder / "best.safetensors",
                fit["sha"],
                "detection",
                validation=score,
                metric="Vision3 small_AP50",
                epoch=epoch,
                files=files,
                parent=fit["config"].get("parent"),
            )
    if land:
        add("maps23/land", land, history["maps23/land"]["sha256"], "land")
    if base:
        for k in ("change/difference", "fusion/gated"):
            path = base / k / "best.safetensors"
            if path.exists():
                add(
                    k,
                    path,
                    rp.read(RESULTS / "vision3b_best_sha256.json")[k],
                    k.split("/")[0],
                )
    if not records:
        raise ValueError("No verified local inputs")
    return {
        "schema": 2,
        "private": True,
        "models": records,
        "bundle": str(bundle.resolve()) if bundle else None,
        "historical_references": len(history),
    }


def detectors(index):
    keys = [k for k, r in index["models"].items() if r["task"] == "detection"]
    return sorted(keys, key=lambda k: (-index["models"][k]["validation"], k))[:3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--vision", type=Path, nargs="*", default=[])
    parser.add_argument("--land", type=Path)
    parser.add_argument("--vision3", type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts/registry-v2.json"))
    args = parser.parse_args()
    data = build(args.bundle, args.vision, args.land, args.vision3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False))
    print(len(data["models"]), "verified private entries")
