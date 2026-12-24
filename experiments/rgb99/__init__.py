"""Private EuroSAT RGB follow-up. Keep evaluation labels outside candidate selection."""

import argparse
import csv
import gc
import os
import re
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from flagship.data import base_path, data_folder
from flagship.official import rgb_config
from flagship.published import matches_rgb
from flagship.runner import freeze_json, make_model, split
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from openaerialai.tracks.common import restore, trainable
from openaerialai.tracks.prepare import digest

PARENT = "3e41beb48eb8a9f2705cb9ec2496ec948131384817d7b77c3975f8fefe22b634"
SIZES = {"train": 16200, "val": 5400}
POOLS = ("cls", "cls_mean", "multilevel")
CS = (1.0, 30.0, 500.0, 10000.0)
EPOCHS = 4
CHUNK = 256
NAME = "openaerialai-flagship-rgb02"


def save(path, state):
    tmp = path.with_suffix(".pending")
    save_file({k: t.detach().cpu().contiguous() for k, t in state.items()}, str(tmp))
    tmp.replace(path)
    return digest(path)


def parent(root):
    return root / "runs/flagship-official01/torchgeo/rgb-adaptation/best.safetensors"


def check_inputs(root):
    if (
        version("geo-eval-harness") != "0.5.0"
        or load(root / "torchgeo-eurosat-ready.json")["version"] != "0.5.0"
    ):
        raise ValueError("Use completed TorchGeo 0.5.0 inputs")
    if digest(parent(root)) != PARENT:
        raise ValueError("Expected the original Flagship RGB01 LoRA winner")
    info = load(data_folder(root, "ucmerced") / "ucmerced.flagship.json")
    base, sha = base_path(root, "large")
    if digest(base) != sha or info["base"] != sha or info["counts"] != [1260, 420, 420]:
        raise ValueError("Unexpected UC Merced or DINOv2 inputs")
    return info


def stage_split(folder, part, dataset, end):
    if part not in SIZES or len(dataset) != SIZES[part]:
        raise ValueError("Only official training and validation splits may be staged")
    assets = {}
    for start in range(0, len(dataset), CHUNK):
        check(end)
        path = folder / f"{part}-{start:05}.safetensors"
        receipt = path.with_suffix(".json")
        if not (
            path.exists() and receipt.exists() and digest(path) == load(receipt)["sha"]
        ):
            samples = [
                dataset[i] for i in range(start, min(start + CHUNK, len(dataset)))
            ]
            x = torch.stack([s["image"] for s in samples]).float()
            y = torch.tensor([int(s["label"]) for s in samples])
            if (
                x.shape[1:] != (3, 64, 64)
                or not torch.isfinite(x).all()
                or not ((y >= 0) & (y < 10)).all()
            ):
                raise ValueError("Unexpected EuroSAT batch")
            write(receipt, {"sha": save(path, {"x": x, "y": y})})
        assets[path.name] = load(receipt)["sha"]
        print("Prepared", part, min(start + CHUNK, len(dataset)), flush=True)
    return assets


def prepare(root, folder, identity, end):
    from geo_eval_harness.datasets.eurosat import EuroSAT

    if torch.cuda.is_available():
        raise ValueError("Select CPU for preparation")
    folder.mkdir(exist_ok=True, parents=True)
    freeze_json(folder / "identity.json", identity)
    ds = EuroSAT()
    assets = {}
    for part in SIZES:
        data = ds.get_dataset(part, bands=tuple(ds.rgb_bands))
        assets.update(stage_split(folder, part, data, end))
    write(folder / "ready.json", {"identity": identity, "assets": assets})
    print("Ready for Flagship RGB02", flush=True)


def continued(root, out, info, end, device):
    folder = out / "continuation"
    folder.mkdir(exist_ok=True)
    done = folder / "fit.json"
    if done.exists():
        result = load(done)
        for name, sha in result["weights"].items():
            if digest(folder / name) != sha:
                raise ValueError("Changed continuation weights")
        return folder / "best.safetensors"
    x, y = split(root, "ucmerced", info, "train")
    vx, vy = split(root, "ucmerced", info, "validation")
    torch.manual_seed(137)
    model = make_model(root, "ucmerced", info["labels"], "lora", end).to(device)
    restore(model, load_file(str(parent(root))))
    cfg = {
        "batch": 12,
        "seed": 137,
        "epochs": EPOCHS,
        "encoder_lr": 0.00008,
        "head_lr": 0.0005,
        "parent": PARENT,
    }
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in model[0].parameters() if p.requires_grad],
                "lr": cfg["encoder_lr"],
            },
            {"params": model[1].parameters(), "lr": cfg["head_lr"]},
        ],
        foreach=False,
    )
    resume = folder / "resume.pt"
    epoch = (
        torch.load(resume, map_location="cpu", weights_only=True)["epoch"]
        if resume.exists()
        else 0
    )

    def loss(ids):
        b = x[ids.cpu()].to(device).float()
        if torch.rand(()) < 0.5:
            b = b.flip(-1)
        b = b.rot90(int(torch.randint(4, ())), (-2, -1))
        size = (224, 224, 112, 64)[int(torch.randint(4, ()))]
        if size < 224:
            b = F.interpolate(b, size, mode="area")
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits = model(b)
        return F.cross_entropy(
            logits.float(), y[ids.cpu()].to(device).long(), label_smoothing=0.05
        )

    @torch.no_grad()
    def validate():
        nonlocal epoch
        total = 0.0
        for b, t in zip(vx.split(12), vy.split(12), strict=True):
            check(end)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                z = model(b.to(device))
            total += float(
                F.cross_entropy(z.float(), t.to(device).long(), reduction="sum")
            )
        path = folder / f"epoch-{epoch + 1:02}.safetensors"
        score = total / len(vy)
        write(
            path.with_suffix(".json"),
            {"loss": score, "sha": save(path, trainable(model))},
        )
        epoch += 1
        print("UC Merced LoRA", epoch, score, flush=True)
        return score

    result = train(
        model,
        opt,
        folder,
        end,
        config=cfg,
        count=len(y),
        device=device,
        loss_fn=loss,
        validate=validate,
    )
    weights = {
        f"epoch-{i:02}.safetensors": load(folder / f"epoch-{i:02}.json")["sha"]
        for i in range(1, EPOCHS + 1)
    }
    weights["best.safetensors"] = save(folder / "best.safetensors", trainable(model))
    write(done, {**result, "config": cfg, "weights": weights})
    resume.unlink(missing_ok=True)
    return folder / "best.safetensors"


def representations(encoder, images):
    y = encoder(pixel_values=images, output_hidden_states=True)
    last = y.last_hidden_state.float()
    return {
        "cls": F.normalize(last[:, 0], dim=1),
        "mean": F.normalize(last[:, 1:].mean(1), dim=1),
        "middle": F.normalize(y.hidden_states[-7][:, 1:].float().mean(1), dim=1),
    }


def pool(features, kind):
    if kind == "cls":
        return features["cls"]
    if kind not in POOLS:
        raise ValueError(kind)
    keys = ["cls", "mean"] + (["middle"] if kind == "multilevel" else [])
    return F.normalize(torch.cat([features[k] for k in keys], dim=1), dim=1)


@torch.inference_mode()
def extract(root, folder, out, assets, checkpoint, end, device):
    from flagship.torchgeo_model import FlagshipRGB
    from geo_eval_harness.datasets.eurosat import EuroSAT

    ds = EuroSAT()
    net = None
    for name, sha in sorted(assets.items()):
        check(end)
        dst = out / name
        record = dst.with_suffix(".json")
        if dst.exists() and record.exists() and digest(dst) == load(record)["sha"]:
            continue
        if name.split("-")[0] not in SIZES or digest(folder / name) != sha:
            raise ValueError("Invalid development data " + name)
        if net is None:
            net = (
                FlagshipRGB(
                    ds.select_band_specs(ds.rgb_bands),
                    root=root,
                    checkpoint=checkpoint,
                    sha256=digest(checkpoint),
                )
                .to(device)
                .eval()
            )
        batch = load_file(str(folder / name))
        values = []
        for b in batch["x"].split(16):
            check(end)
            b = F.interpolate(b.to(device), 224, mode="bilinear", align_corners=False)
            values.append(
                {
                    k: a.cpu()
                    for k, a in representations(
                        net.encoder, net.normalize_inputs(b)
                    ).items()
                }
            )
        state = {k: torch.cat([v[k] for v in values]) for k in values[0]}
        write(record, {"sha": save(dst, dict(state, y=batch["y"]))})
        print("Features", out.name, name, flush=True)


def probe_weights(probe):
    return {
        "weight": torch.from_numpy(probe.coef_),
        "bias": torch.from_numpy(probe.intercept_),
        "classes": torch.as_tensor(probe.classes_),
    }


def screen(out, assets, tag, end, device):
    from geo_eval_harness.linear import LogisticRegression

    batches = {}
    for part, n in SIZES.items():
        chunks = [
            load_file(str(out / name))
            for name in sorted(assets)
            if name.startswith(part + "-")
        ]
        batches[part] = {k: torch.cat([b[k] for b in chunks]) for k in chunks[0]}
        if len(batches[part]["y"]) != n:
            raise ValueError("Incomplete development features")
    records = []
    for kind in POOLS:
        tx = pool(batches["train"], kind)
        vx = pool(batches["val"], kind)
        for c in CS:
            check(end)
            path = out / f"probe-{kind}-{c:g}.safetensors"
            report = path.with_suffix(".json")
            if not report.exists():
                clf = LogisticRegression(
                    C=c, max_iter=2000, tol=1e-6, random_state=0, device=device
                )
                clf.fit(tx, batches["train"]["y"])
                predicted = torch.as_tensor(clf.predict(vx))
                correct = int((predicted == batches["val"]["y"]).sum())
                write(
                    report,
                    {
                        "encoder": tag,
                        "pool": kind,
                        "C": c,
                        "validation_correct": correct,
                        "sha": save(path, probe_weights(clf)),
                    },
                )
            item = load(report)
            if digest(path) != item["sha"]:
                raise ValueError("Changed development probe")
            records.append(item)
            print("Validation", tag, kind, c, item["validation_correct"], flush=True)
    return records


def lock(out, records, candidates):
    if len(records) != len(candidates) * len(POOLS) * len(CS):
        raise ValueError("Incomplete validation sweep")
    choice = max(records, key=lambda r: r["validation_correct"])
    path = candidates[choice["encoder"]]
    selection = {
        "validation": choice,
        "encoder_sha": digest(path),
        "checkpoint": str(path),
    }
    freeze_json(out / "selection.json", selection)
    return selection


def cached_embeddings(original, folder, end):
    def embed(model, dataloader, device, *, verbose, split=""):
        check(end)
        path = folder / f"{split}.safetensors"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            if digest(path) != load(receipt)["sha"]:
                raise ValueError("Changed final features")
            data = load_file(str(path))
            return data["x"].numpy(), data["y"].numpy()
        x, y = original(model, dataloader, device, verbose=verbose, split=split)
        sha = save(path, {"x": torch.from_numpy(x), "y": torch.from_numpy(y)})
        write(receipt, {"sha": sha})
        return x, y

    return embed


def record_fit(original, folder, end):
    def fit(probe, X, y):
        check(end)
        result = original(probe, X, y)
        tag = "refit" if len(y) == 21600 else f"c-{probe.C:.16g}"
        path = folder / (tag + ".safetensors")
        sha = save(path, probe_weights(probe))
        write(
            path.with_suffix(".json"),
            {"C": float(probe.C), "samples": len(y), "sha": sha},
        )
        return result

    return fit


def final(root, out, selection, end):
    from geo_eval_harness import cli
    from geo_eval_harness import main as bench
    from geo_eval_harness.linear import LogisticRegression

    if (
        load(out / "selection.json") != selection
        or digest(Path(selection["checkpoint"])) != selection["encoder_sha"]
    ):
        raise ValueError("Unverified winner")
    folder = out / "official"
    folder.mkdir(exist_ok=True)
    config = rgb_config(root, folder, selection["checkpoint"], selection["encoder_sha"])
    config["model"].update(name=NAME, target="rgb99.model.SelectedRGB")
    config["model"]["kwargs"]["representation"] = selection["validation"]["pool"]
    freeze_json(folder / "run.json", config)
    os.environ["RGB02_DEADLINE"] = str(end)
    with (
        patch.object(
            bench, "embed_split", cached_embeddings(bench.embed_split, folder, end)
        ),
        patch.object(
            LogisticRegression, "fit", record_fit(LogisticRegression.fit, folder, end)
        ),
    ):
        cli.main(["run", "--config", str(folder / "run.json"), "--resume"])
    with (folder / "torchgeo-results.csv").open(encoding="utf8", newline="") as f:
        (row,) = [r for r in csv.DictReader(f) if matches_rgb(r) and r["name"] == NAME]
    files = sorted(folder.glob("c-*.safetensors")) + [folder / "refit.safetensors"]
    if len(files) != 41 or any(
        digest(p) != load(p.with_suffix(".json"))["sha"] for p in files
    ):
        raise ValueError("Incomplete final probe weights")
    value = float(row["metric_value"])
    return {
        "metric": "accuracy",
        "score": value,
        "target_met": value >= 0.99,
        "correct": round(value * 5400),
        "official_row": row,
        "difference_pp_vs_rgb01": 100 * (value - 5297 / 5400),
        "selection": selection,
    }


def run(root, stage, source, run_id, end):
    os.chdir(root)
    info = check_inputs(root)
    identity = {
        "source": source,
        "parent": PARENT,
        "ucmerced": info,
        "suite": version("geo-eval-harness"),
        "torchgeo": version("torchgeo"),
    }
    folder = root / "rgb02-data" / source
    if stage == "prepare":
        prepare(root, folder, identity, end)
        return
    if not torch.cuda.is_available() or not any(
        n in torch.cuda.get_device_name() for n in ("L4", "A100")
    ):
        raise ValueError("Select an L4 or A100")
    ready = load(folder / "ready.json")
    if ready["identity"] != identity:
        raise ValueError("Use matching RGB02 CPU output")
    out = root / "runs" / run_id / "rgb02"
    out.mkdir(parents=True, exist_ok=True)
    freeze_json(
        out / "identity.json",
        {
            "ready": digest(folder / "ready.json"),
            "torch": str(torch.__version__),
            "transformers": version("transformers"),
        },
    )
    if (out / "official-summary.json").exists():
        print("Already complete", out, flush=True)
        return
    device = torch.device("cuda:0")
    write(out / "progress.json", {"stage": "continuation"})
    candidates = {
        "original": parent(root),
        "continued": continued(root, out, info, end, device),
    }
    records = []
    for tag, path in candidates.items():
        directory = out / tag
        directory.mkdir(exist_ok=True)
        freeze_json(directory / "encoder.json", {"sha": digest(path)})
        write(out / "progress.json", {"stage": "screen", "candidate": tag})
        extract(root, folder, directory, ready["assets"], path, end, device)
        records.extend(screen(directory, ready["assets"], tag, end, device))
        gc.collect()
        torch.cuda.empty_cache()
    selection = lock(out, records, candidates)
    write(out / "progress.json", {"stage": "official", "selection": selection})
    check(end)
    result = final(root, out, selection, end)
    weights = {
        str(p.relative_to(out)): digest(p)
        for pat in (
            "continuation/*.safetensors",
            "*/probe-*.safetensors",
            "official/c-*.safetensors",
            "official/refit.safetensors",
        )
        for p in out.glob(pat)
    }
    if len(weights) != EPOCHS + 1 + len(records) + 41:
        raise ValueError("Missing or extra learned weights")
    write(
        out / "weights.json", {"base": info["base"], "parent": PARENT, "new": weights}
    )
    write(out / "official-summary.json", result)
    write(out / "progress.json", {"stage": "complete"})
    print("Flagship RGB02 complete", result["score"], out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--run-id", default="flagship-rgb02")
    parser.add_argument("--minutes", type=int, required=True)
    args = parser.parse_args()
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.run_id)
        or not 5 <= args.minutes <= 360
    ):
        parser.error("Invalid run ID or time window")
    torch.set_num_threads(2)
    try:
        run(
            args.root.resolve(),
            args.stage,
            args.source,
            args.run_id,
            monotonic() + 60 * args.minutes,
        )
    except Pause:
        print("Paused. Keep the full private folder and rerun unchanged.", flush=True)
        raise SystemExit(75) from None
