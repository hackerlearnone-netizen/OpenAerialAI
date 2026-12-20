"""F and G are fresh supervised fits, independent of spatial checkpoints."""

import shutil

import torch

from openaerialai.adaptation.models import FAMILY, registry
from openaerialai.landcover_suite import EXPERTS
from openaerialai.tracks.common import predict, resident
from openaerialai.tracks.prepare import read
from openaerialai.tracks.rgb import ranked
from openaerialai_studies.engine import DEVICE, SEEDS, fit, save, scores, statistics
from openaerialai_studies.public import SPLITS, aerial_family, classification

from .data import load
from .spatial import Head, RGBFeatures, base


def experts(task):
    if task == "ms":
        return {"terra-base-lora8": None}
    choices = (
        registry().select(FAMILY, ["dino"])
        if task == "eurosat"
        else aerial_family().select("aerial_rgb")
    )
    return {
        **{e.name + "-frozen": e for e in choices},
        "dino-lora16": next(e for e in choices if e.name == "dino"),
    }


def benchmark(root, local, out, deadline, task, info):
    bank = root / "dg-v1" / "data"
    labels = info["labels"]
    data = resident({k: read(bank, task + "_" + k, info["files"][k]) for k in SPLITS})
    report = dict(task=task, public=info, groups={})
    batch = 32 if task == "ms" else 64
    for key, e in experts(task).items():
        rows = []
        group = report["groups"][key] = {"runs": rows}
        if e:
            path = local / e.name
            path.mkdir(exist_ok=True)
            file = EXPERTS[e.name].cfg.MODEL_FILENAME
            if not (path / file).exists():
                shutil.copyfile(root / "cache" / e.name / file, path / file)
        frozen = None
        for seed in SEEDS[:3]:
            folder = out / f"{key}-{seed}"
            result = folder / "result.json"
            if result.exists():
                rows.append(load(result))
                continue
            torch.manual_seed(seed)
            current = data
            if key.endswith("-frozen"):
                if frozen is None:
                    enc = e.loader(path, torch.device(DEVICE), deadline).eval().requires_grad_(False)
                    features = RGBFeatures(enc, e.feature_fn)
                    frozen = {
                        k: (predict(features, x, deadline, batch), y) for k, (x, y) in data.items()
                    }
                    del features, enc
                current = frozen
                torch.manual_seed(seed)
                model = Head(current["train"][0].shape[1], len(labels))
            elif e:
                model = ranked(e, e.loader(path, torch.device(DEVICE), deadline), 16, seed)
                torch.manual_seed(seed)
                model.head = torch.nn.Linear(EXPERTS[e.name].cfg.FEATURE_SIZE, len(labels))
            else:
                model = base(local, 8, seed)
            model.to(DEVICE)
            meta = fit(
                model,
                current,
                folder,
                deadline,
                seed=seed,
                lr=3e-4 if task == "ms" else 5e-4,
                epochs=12,
                batch=batch,
                calibrate=False,
            )
            p = scores(model, current, 1.0, deadline, batch)["test"]
            row = dict(seed=seed, fit=meta, test=classification(p, current["test"][1].cpu(), labels))
            from openaerialai.environment_gpu import _write_json_atomic

            _write_json_atomic(result, row)
            rows.append(row)
            save(out, report)
            del model, current
        group["accuracy"] = statistics([{"test": row["test"]} for row in rows])["test"]
        del frozen
    save(out, report, True)
    return report
