"""Direct inference only. Use published test partitions and upstream metrics separately."""

import sys
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from auto_e2e import COUNT, data_path, load_system
from burn_tpu.worker import atlas_samples
from flagship.runner import freeze_json
from hl.checkpoint import Pause, check
from hl.data import AID_HASHES, SOURCES, load, write

from openaerialai.tracks.prepare import digest, read
from openaerialai_studies.public import PUBLIC

RGB = ("eurosat", "ucmerced", "aid")
SCOPE = "Direct inference on published test splits. No probe, HPO, leaderboard rank or submission."


def split_identity(key, info, panel):
    if info["files"]["test"] != panel["test"] or info["labels"] != panel["labels"]:
        raise ValueError("Prepared inputs changed")
    if key == "aid":
        from importlib.resources import files

        published = (
            files("geo_eval_harness").joinpath("checksums/aid.sha256").read_text()
        )
        hashes = {
            name: sha
            for sha, name in (s.split() for s in published.splitlines() if s.strip())
        }
        expected = [hashes[f"aid-{part}.txt"] for part in ("train", "val", "test")]
        if info["source"] != hashes["AID.zip"] or expected != list(AID_HASHES):
            raise ValueError("AID source differs from the published protocol")
    else:
        expected = list(PUBLIC[key][2])
        if info["manifests"] != expected:
            raise ValueError("Changed TorchGeo partition")
    return expected[-1]


def direct(model, images, labels):
    # No task hint. Map the returned semantic label, never the expert's local numeric ID.
    answers = model.predict(images)
    if len(answers) != len(images):
        raise ValueError("Missing output slots")
    return [
        labels.index(a.value) if isinstance(a.value, str) and a.value in labels else -1
        for a in answers
    ]


def classification(model, key, x, y, labels, folder, end):
    from geo_eval_harness.results import bootstrap_accuracy

    if (
        len(x) != COUNT[key]
        or y.shape != (len(x),)
        or set(y.tolist()) != set(range(len(labels)))
    ):
        raise ValueError("Incomplete test split")
    file = folder / (key + "-predictions.json")
    pred = load(file) if file.exists() else []
    if len(pred) > len(x):
        raise ValueError("Corrupt resume offset")
    for start in range(len(pred), len(x), 16):
        check(end)
        pred.extend(direct(model, list(x[start : start + 16]), labels))
        if len(pred) % 256 == 0 or len(pred) == len(x):
            write(file, pred)
            print(key, len(pred), "/", len(x), flush=True)
    score, lo, hi = bootstrap_accuracy(y.numpy(), np.asarray(pred), n_boot=200, seed=0)
    return {
        "accuracy": score,
        "ci95": [lo, hi],
        "n": len(y),
        "out_of_vocabulary_or_missing": pred.count(-1),
        "evaluator": "geo_eval_harness.results.bootstrap_accuracy",
        "input": "original RGB cache",
    }


def burn(model, data, folder, end):
    from terratorch.tasks.tiled_inference import tiled_inference
    from torchmetrics.classification import MulticlassJaccardIndex

    metric = MulticlassJaccardIndex(num_classes=2, ignore_index=2, average="macro")
    path = folder / "burn-progress.json"
    progress = load(path) if path.exists() else {"n": 0, "matrix": [[0, 0], [0, 0]]}
    metric.confmat.copy_(torch.tensor(progress["matrix"]))

    def forward(tiles, **kwargs):
        answers = model.predict(list(tiles))
        if len(answers) != len(tiles) or any(
            a.family != "burn" or a.value is None for a in answers
        ):
            raise ValueError(
                "Missing segmentation output. Cannot report a complete score."
            )
        masks = torch.stack([a.value for a in answers])
        return torch.nn.functional.one_hot(masks.long(), 2).movedim(-1, 1).float()

    for i, sample in enumerate(atlas_samples(data)):
        if i < progress["n"]:
            continue
        check(end)
        scores = tiled_inference(
            forward,
            sample["image"],
            out_channels=2,
            crop=224,
            stride=192,
            batch_size=4,
            device="cpu",
        )
        metric.update(scores.argmax(1), sample["mask"].long())
        progress = {"n": i + 1, "matrix": metric.confmat.tolist()}
        write(path, progress)
        if (i + 1) % 10 == 0:
            print("Burn Scars", i + 1, "/ 120", flush=True)
    if progress["n"] != 120:
        raise ValueError("Incomplete Burn Scars")
    return {
        "n": 120,
        "mIoU": float(metric.compute()),
        "evaluator": "MulticlassJaccardIndex",
        "input": "GEO-Bench-2 native grid, TerraTorch blended one-hot masks",
        "seeds": 1,
    }


def run(root, source, minutes, evaluator):
    if not torch.cuda.is_available() or not any(
        s in torch.cuda.get_device_name() for s in ("L4", "A100")
    ):
        raise ValueError("Select L4 or A100")
    if not 5 <= minutes <= 360 or version("geo-eval-harness") != "0.5.0":
        raise ValueError("Unexpected duration or metric version")
    end = monotonic() + 60 * minutes
    base = root / "auto-v1/runs/auto01"
    out = root / "auto-v1/runs/public-test01"
    out.mkdir(parents=True, exist_ok=True)
    plan = load(base / "plan.json")
    if plan["source"] != source:
        raise ValueError("Use matching Auto01 CPU preparation")
    identity = {
        "plan": digest(base / "plan.json"),
        "torch": str(torch.__version__),
        "software": {
            k: version(k)
            for k in ("timm", "transformers", "terratorch", "open-clip-torch")
        },
    }
    freeze_json(base / "runtime.json", identity)
    model = load_system(root, base, plan, torch.device("cuda:0"), end)
    identity["gate"] = digest(base / "gate.json")
    freeze_json(base / "locked.json", identity)
    freeze_json(
        out / "identity.json",
        {
            "auto": identity,
            "evaluator": evaluator,
            "torchmetrics": version("torchmetrics"),
        },
    )
    inputs = load(root / "champions-v1/data/ready.json")["inputs"]
    results = {}
    for key in RGB:
        panel = plan["panels"][key]
        split = split_identity(key, inputs[key], panel)
        file = out / (key + ".json")
        if not file.exists():
            x, y = read(data_path(root, key), key + "_test", panel["test"])
            result = classification(model, key, x, y, panel["labels"], out, end)
            write(file, dict(result, test_split_sha256=split))
            del x, y
        results[key] = load(file)
        print(key, results[key], flush=True)
    data = root.parent / "flagship-v1/data/geobenchv2/burn_scars"
    archive = data / "geobench_burn_scars.tortilla"
    if archive.is_file():
        if digest(archive) != SOURCES["burn"][1]:
            raise ValueError("Changed GEO-Bench-2 archive")
        file = out / "burn.json"
        if not file.exists():
            write(file, burn(model, data, out, end))
        results["burn"] = load(file)
        print("Burn Scars", results["burn"], flush=True)
    else:
        print(
            "Burn Scars skipped: missing Flagship GEO-Bench-2 CPU archive", flush=True
        )
    write(
        out / "summary.json",
        {
            "scope": SCOPE,
            "source": source,
            "seed": plan["seed"],
            "scores": results,
            "excluded": {"resisc45": "Unverified training/test overlap"},
            "burn_complete": "burn" in results,
        },
    )
    print("Saved", out / "summary.json", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    try:
        run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
    except Pause:
        raise SystemExit(75) from None
