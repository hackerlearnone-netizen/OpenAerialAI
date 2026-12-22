"""Private combined registry with lineage, no publication authorization."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import model_registry_v2 as v2
else:
    import model_registry_v2 as v2


def build(earlier, later, new, bundle=None, land=None, vision3=None, sensors=None):
    data = v2.build(bundle, [earlier, later], land, vision3)
    data.update(schema=3, publish=False)
    models = data["models"]
    route = v2.rp.read(new / "route.json")
    files = v2.rp.read(new / "weights.json")["15-faster"]
    folder = new / "15-faster"
    fit = v2.rp.read(folder / "fit.json")
    if (
        fit["sha"] != files["best.safetensors"]
        or fit["config"]["parent"] != models["11-faster"]["sha256"]
        or route["checkpoint"] != fit["sha"]
    ):
        raise ValueError("Broken lineage")
    for name, sha in files.items():
        v2.verify(folder / name, sha)
    models["15-faster"] = {
        "path": str((folder / "best.safetensors").resolve()),
        "sha256": fit["sha"],
        "validation": fit["score"],
        "task": "detection",
        "parent": "11-faster",
    }
    if route["model"] not in ("18-baseline", "14-ensemble", "15-faster") or route[
        "parents"
    ] != ["11-faster", "13-fcos", "13-context"]:
        raise ValueError("Invalid route")
    policy = v2.rp.read(new / route["model"] / "policy.json")
    if route["thresholds"] != policy["thresholds"] or not all(
        0.05 <= route["thresholds"][str(i)] <= 0.9 for i in range(1, 11)
    ):
        raise ValueError("Changed thresholds")
    data["route"] = route
    data["sensor_trials"] = {}
    if sensors:
        for task, weights in v2.rp.read(sensors / "weights.json").items():
            if task not in ("23", "24", "25", "26", "27"):
                raise ValueError(task)
            for name, sha in weights.items():
                v2.verify(sensors / task / name, sha)
            data["sensor_trials"][task] = {
                "weights": weights,
                "metrics": v2.rp.read(sensors / task / "result.json"),
                "status": "private trial",
                "path": str((sensors / task).resolve()),
            }
    for row in models.values():
        row["release"] = "private review required"
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("earlier", "later", "new"):
        p.add_argument(name, type=Path)
    for name in ("bundle", "land", "vision3", "sensors"):
        p.add_argument("--" + name, type=Path)
    data = build(**vars(p.parse_args()))
    dest = Path("artifacts/registry-v3.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, indent=2, allow_nan=False))
