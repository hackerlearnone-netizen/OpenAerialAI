"""Frozen supervised EuroSAT audit. No expert, threshold or ensemble fitting."""

import csv
import gc
import os
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from arena.trial import score
from champions.router import apply, validate
from dg.data import verify
from flagship.official import rgb_config
from flagship.published import matches_rgb
from flagship.runner import freeze_json
from hl.checkpoint import check
from hl.data import load, write
from rgb99 import cached_embeddings, record_fit
from safetensors.torch import load_file

from openaerialai.tracks.prepare import digest, read
from openaerialai_studies.public import PUBLIC

KEYS = ("convnext_t-lora", "large-lora", "base-lora")
SEEDS = (137, 2026)
RUN = "smart-rgb01"


def audit_split(dataset, part, expected, labels):
    i = ("train", "val", "test").index(part)
    file = Path("data/eurosat") / dataset.split_filenames[part]
    if digest(file) != PUBLIC["eurosat"][2][i]:
        raise ValueError("EuroSAT manifest mismatch: " + part)
    names = [
        Path(line.strip()).stem
        for line in file.read_text().splitlines()
        if line.strip()
    ]
    actual = [(Path(name).stem, int(y)) for name, y in dataset.samples]
    if (
        len(names) != len(set(names))
        or len(actual) != len(names)
        or len(expected) != len(names)
    ):
        raise ValueError("Duplicate or missing EuroSAT tiles")
    lookup = dict(zip(names, expected.tolist(), strict=True))
    if set(lookup) != {k for k, _ in actual} or any(
        lookup[k] != y or k.split("_")[0] != labels[y] for k, y in actual
    ):
        raise ValueError("EuroSAT label or membership mismatch")
    return set(names), [y for _, y in actual]


def policy_scores(pred, y, labels, policies):
    if set(pred) != set(KEYS):
        raise ValueError("Require all three experts")
    result = {
        k: score(validate(p, len(y), len(labels)), y, labels) for k, p in pred.items()
    }
    for name, policy in policies.items():
        order = policy["order"]
        if not order or not set(order) <= set(KEYS) or len(set(order)) != len(order):
            raise ValueError("Unexpected router experts")
        p, calls = apply(pred, order, policy["thresholds"])
        result[name] = {**score(p, y, labels), "simulated_calls": calls}
    return result


def metadata(root):
    arena = root / "arena-v1/smart-runs/smart02"
    champs = root / "champions-v1/runs/champions01"
    v1 = load(arena / "eurosat-full-42/final_router.json")
    v2 = load(champs / "router_v2.json")["eurosat"]
    policies = {
        "smart02": {k: v1[k] for k in ("order", "thresholds")},
        "router_v2": v2["policy"],
    }
    return (
        champs,
        policies,
        {"smart02": v1["test"]["accuracy"], "router_v2": v2["test"]["accuracy"]},
    )


def prepare(root, out, source, end):
    from geo_eval_harness.datasets.eurosat import EuroSAT

    from .restore import restore_expert

    if torch.cuda.is_available():
        raise ValueError("Use CPU for preparation")
    cache = root / "dg-v1/data"
    info = verify(cache, "eurosat")
    ds = EuroSAT()
    labels = list(ds.class_names)
    if info["labels"] != labels:
        raise ValueError("Unexpected class mapping")
    seen = set()
    for part, smart in zip(
        ("train", "val", "test"), ("train", "validation", "test"), strict=True
    ):
        check(end)
        dataset = ds.get_dataset(part, bands=tuple(ds.rgb_bands))
        _, y = read(cache, "eurosat_" + smart, info["files"][smart])
        ids, ordered = audit_split(dataset, part, y, labels)
        if seen & ids:
            raise ValueError("Overlapping splits")
        seen.update(ids)
        print("Verified", part, len(ids), flush=True)
    champs, policies, targets = metadata(root)
    bank = root / "champions-v1/data"
    ready = load(bank / "ready.json")
    if (
        ready["inputs"]["eurosat"]["files"] != info["files"]
        or digest(bank / "eurosat.safetensors") != ready["panels"]["eurosat"]["sha"]
    ):
        raise ValueError("Changed Champions replay")
    saved = load_file(str(bank / "eurosat.safetensors"))
    if not torch.equal(saved["test"], y):
        raise ValueError("Changed replay labels")
    replay = policy_scores(
        {k: saved["test." + k].float() for k in KEYS}, y.long(), labels, policies
    )
    for name, value in targets.items():
        if abs(replay[name]["accuracy"] - value) > 1e-6:
            raise ValueError("Archived policy mismatch: " + name)
    freeze_json(out / "replay42.json", replay)
    print(
        "Archived JPEG predictions only",
        {k: v["accuracy"] for k, v in replay.items()},
        flush=True,
    )
    weights = load(champs / "weights.json")
    selected = {}
    for seed in SEEDS:
        for key in KEYS:
            check(end)
            rel = f"eurosat-champions-{seed}/{key}/best.safetensors"
            row = weights[rel]
            if (row["seed"], row["task"], row["expert"], row["labels"]) != (
                seed,
                "eurosat",
                key,
                labels,
            ):
                raise ValueError("Wrong Champions task or checkpoint")
            cfg = {
                "root": str(root),
                "checkpoint": str(champs / rel),
                "expert": key,
                "sha256": row["sha256"],
            }
            net = restore_expert(**cfg)
            with torch.inference_mode():
                logits = net(torch.zeros(1, 3, 64, 64))
                if logits.shape != (1, 10) or not torch.isfinite(logits).all():
                    raise ValueError("Invalid expert output")
            del net
            gc.collect()
            selected[f"{seed}-{key}"] = cfg
            print("Verified frozen checkpoint", seed, key, flush=True)
    freeze_json(
        out / "ready.json",
        {
            "source": source,
            "labels": labels,
            "policies": policies,
            "weights": selected,
            "test_labels": ordered,
            "torchgeo": version("torchgeo"),
            "timm": version("timm"),
            "protocol": "supervised EuroSAT adaptation, separate from transfer ranking",
        },
    )
    print("Ready for Smart RGB GPU", flush=True)


def predictions(folder, checkpoint, y):
    test = folder / "test.safetensors"
    if digest(test) != load(test.with_suffix(".json"))["sha"]:
        raise ValueError("Changed test cache")
    data = load_file(str(test))
    if not torch.equal(data["y"], y):
        raise ValueError("Unexpected TorchGeo test order")
    state = load_file(str(checkpoint))
    frozen = torch.nn.functional.linear(
        data["x"].float(), state["1.weight"].float(), state["1.bias"].float()
    ).softmax(1)
    path = folder / "refit.safetensors"
    if digest(path) != load(path.with_suffix(".json"))["sha"]:
        raise ValueError("Changed linear probe")
    probe = load_file(str(path))
    if not torch.equal(probe["classes"], torch.arange(10)):
        raise ValueError("Wrong probe class order")
    fresh = torch.nn.functional.linear(
        data["x"].to(probe["weight"]), probe["weight"], probe["bias"]
    ).softmax(1)
    return frozen, fresh.float()


def measure(folder, tag, kwargs, y, end):
    from geo_eval_harness import cli
    from geo_eval_harness import main as bench
    from geo_eval_harness.linear import LogisticRegression

    folder.mkdir(exist_ok=True)
    if digest(Path(kwargs["checkpoint"])) != kwargs["sha256"]:
        raise ValueError("Changed expert")
    cfg = rgb_config(kwargs["root"], folder, kwargs["checkpoint"], kwargs["sha256"])
    name = "oaai-supervised-" + tag
    cfg["model"] = {"name": name, "target": "smart_rgb.model.Frozen", "kwargs": kwargs}
    freeze_json(folder / "run.json", cfg)
    os.environ["SMART_RGB_END"] = str(end)
    if not (folder / "done.json").exists():
        with (
            patch.object(
                bench, "embed_split", cached_embeddings(bench.embed_split, folder, end)
            ),
            patch.object(
                LogisticRegression,
                "fit",
                record_fit(LogisticRegression.fit, folder, end),
            ),
        ):
            cli.main(["run", "--config", str(folder / "run.json"), "--resume"])
    with (folder / "torchgeo-results.csv").open(encoding="utf8", newline="") as stream:
        (row,) = [
            v for v in csv.DictReader(stream) if matches_rgb(v) and v["name"] == name
        ]
    frozen, fresh = predictions(folder, kwargs["checkpoint"], y)
    if (
        abs(float((fresh.argmax(1) == y).double().mean()) - float(row["metric_value"]))
        > 1e-6
    ):
        raise ValueError("Saved probe differs from harness")
    freeze_json(folder / "done.json", row)
    return frozen, fresh, row


def evaluate(out, source, end):
    if not torch.cuda.is_available() or not any(
        k in torch.cuda.get_device_name() for k in ("L4", "A100")
    ):
        raise ValueError("Select L4 or A100")
    ready = load(out / "ready.json")
    if (
        ready["source"] != source
        or ready["torchgeo"] != version("torchgeo")
        or ready["timm"] != version("timm")
    ):
        raise ValueError("Use matching CPU output")
    freeze_json(
        out / "runtime.json",
        {"ready": digest(out / "ready.json"), "torch": str(torch.__version__)},
    )
    y = torch.tensor(ready["test_labels"])
    results = {
        "protocol": ready["protocol"],
        "archived_jpeg_seed42": load(out / "replay42.json"),
        "by_seed": {},
    }
    for seed in SEEDS:
        frozen, probes, rows = {}, {}, {}
        for key in KEYS:
            check(end)
            tag = f"{seed}-{key}"
            print("Frozen expert", tag, flush=True)
            write(out / "progress.json", {"current": tag})
            frozen[key], probes[key], rows[key] = measure(
                out / tag, tag, ready["weights"][tag], y, end
            )
            gc.collect()
            torch.cuda.empty_cache()
        results["by_seed"][str(seed)] = {
            "original_heads": policy_scores(
                frozen, y, ready["labels"], ready["policies"]
            ),
            "linear_probes": policy_scores(
                probes, y, ready["labels"], ready["policies"]
            ),
            "harness_rows": rows,
        }
    for kind in ("original_heads", "linear_probes"):
        results["mean_" + kind] = {
            name: sum(s[kind][name]["accuracy"] for s in results["by_seed"].values())
            / len(SEEDS)
            for name in (*KEYS, *ready["policies"])
        }
        print(kind, results["mean_" + kind], flush=True)
    write(out / "summary.json", results)
    write(out / "progress.json", {"complete": True})


def run(root, stage, source, minutes):
    if version("geo-eval-harness") != "0.5.0" or not 5 <= minutes <= 360:
        raise ValueError("Check harness and duration")
    os.chdir(root)
    torch.set_num_threads(2)
    out = root / "runs" / RUN
    out.mkdir(parents=True, exist_ok=True)
    end = monotonic() + 60 * minutes
    if stage == "prepare":
        prepare(root.parent / "adaptation-v1", out, source, end)
    else:
        evaluate(out, source, end)
