"""Build a reproducible shortlist from private Smart02 outputs, without changing them."""

import math
from safetensors.torch import load_file, save_file
from arena import PANELS, smart, prepared_identity, G4_SOURCE
from arena.data import dataset
from arena.models import encoder
from hl.checkpoint import check
from hl.data import load, write
from openaerialai.tracks.prepare import digest
from .router import validate

OTHER = {"land": "mean_iou", "burn": "mean_iou", "benv2": "macro_ap"}


def shortlist(panel, rows):
    choices = {}
    for method in ("lora", "full"):
        for key, row in rows[method].items():
            if key == "OpenAerialAI":
                continue
            value = row["fit"]["score"]
            if key not in PANELS[panel] or not math.isfinite(value):
                raise ValueError("Invalid Smart finalist")
            if key not in choices or value < choices[key][0]:
                choices[key] = (value, method)
    if not choices:
        raise ValueError("No Smart candidates")
    limit = 1 if panel in OTHER else 3
    return [
        key + "-" + choices[key][1] for key in sorted(choices, key=lambda k: (choices[k][0], k))[:limit]
    ]


def prepare(root, bank, local, deadline, source):
    arena = root / "arena-v1"
    smart_dir = arena / "smart-runs" / "smart02"
    if not load(smart_dir / "progress.json").get("complete"):
        raise ValueError("Finish smart02 first")
    ready = prepared_identity(load(arena / "ready.json"), G4_SOURCE)
    identity = load(smart_dir / "identity.json")
    if identity["inputs"] != ready["inputs"] or identity["source"] != G4_SOURCE:
        raise ValueError("Expected the completed Smart02 snapshot from ab741cc and its original cache")
    bank.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=source, inputs=ready["inputs"], panels={})
    checked = set()
    params = []
    for panel in smart.ORDER:
        check(deadline)
        print("Checking Smart02", panel, flush=True)
        task = (
            "spatial_ms" if panel.startswith("spatial_ms") else "ms" if panel.startswith("ms") else panel
        )
        data, labels = dataset(root, local / panel, ready["inputs"], task, deadline)
        folders = {m: smart_dir / f"{panel}-{m}-42" for m in ("lora", "full")}
        rows = {m: load(f / "summary.json") for m, f in folders.items()}
        keys = shortlist(panel, rows)
        item = dict(task=task, keys=keys, labels=list(labels), scores={})
        tensors = {}
        if panel not in OTHER:
            for part in ("validation", "test"):
                tensors[part] = data[part][1].long().contiguous().clone()
            item["v1"] = load(folders["full"] / "final_router.json")["test"]["accuracy"]
        for name in keys:
            check(deadline)
            key, method = name.rsplit("-", 1)
            row = rows[method][key]
            if list(row["labels"]) != list(labels) or row["counts"] != {
                k: len(v[1]) for k, v in data.items()
            }:
                raise ValueError("Smart split mismatch")
            if key not in checked:
                net, _ = encoder(root, key, deadline)
                del net
                checked.add(key)
            params.append(row["trainable"])
            item["scores"][name] = row["test"]
            if panel not in OTHER:
                saved = load_file(str(folders[method] / key / "pred.safetensors"))
                for part in ("validation", "test"):
                    tensors[part + "." + name] = validate(
                        saved[part].float(), len(tensors[part]), len(labels)
                    )
                hits = (saved["test"].argmax(1) == tensors["test"]).double().mean()
                if abs(float(hits) - row["test"]["accuracy"]) > 1e-6:
                    raise ValueError("Smart test predictions do not match reported result")
        if tensors:
            file = bank / (panel + ".safetensors")
            tmp = file.with_suffix(".tmp")
            save_file(tensors, str(tmp))
            tmp.replace(file)
            item["sha"] = digest(file)
        manifest["panels"][panel] = item
        del data
    write(bank / "ready.json", manifest)
    print(
        "Estimated GB for two repeats of all shortlisted weights",
        round(sum(params) * 8 / 1e9, 2),
        "plus temporary checkpoint headroom (GB)",
        round(max(params) * 32 / 1e9, 2),
        flush=True,
    )
    print("Ready for Router V2 and Champions", flush=True)
