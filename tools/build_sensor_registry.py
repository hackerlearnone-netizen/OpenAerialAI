"""Index historical private checkpoint references from reviewed public reports."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def catalog():
    items = {}
    for name in [
        "sensors01",
        "sensors02",
        "sensors03",
        "sensors04",
        "sensors05",
        "sensors68",
        "sensors10_13",
        "sensors14_17",
        "maps01",
        "maps23",
    ]:
        source = f"results/{name}_summary.json"
        data = json.loads((ROOT / source).read_text())

        def add(key, sha, task, metrics):
            if len(sha) != 64:
                raise ValueError(key)
            items[f"{name}/{key}"] = dict(
                study=name,
                task=task,
                sha256=sha,
                report=source,
                test={
                    k: v
                    for k, v in metrics.items()
                    if k in ("accuracy", "macro_f1", "macro_ap", "AP50", "mean_iou", "mAP")
                },
                status="private-reference",
            )

        if name.startswith("maps"):
            for task, row in data.items():
                add(task, row["fit"]["sha"], task, row["test"])
        elif name == "sensors01":
            for task, rows in data["tasks"].items():
                for kind, row in rows["experts"].items():
                    add(f"{task}/{kind}", row["sha256"], task, row["test"])
        else:
            for path, sha in data["weights"].items():
                if not path.endswith("/best.safetensors"):
                    continue
                *seeds, task, kind, _ = path.split("/")
                study = data["tasks"][task]
                rows = study["runs"][seeds[0]] if seeds else study["experts"]
                if "experts" in rows:
                    rows = rows["experts"]
                row = rows.get("models", rows)[kind]
                if row.get("sha256", sha) != sha:
                    raise ValueError("Mismatched " + path)
                add(path.removesuffix("/best.safetensors"), sha, task, row.get("test", {}))
    return dict(schema=1, models=items)


if __name__ == "__main__":
    data = catalog()
    (ROOT / "results/model_registry.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(len(data["models"]), "private checkpoint references")
