"""Fit on development splits, then benchmark the frozen inference interface."""

import gc
from pathlib import Path
from statistics import mean
from time import monotonic

import numpy as np
import torch
from arena.models import FP32Linear, Patches, encoder, head, tune
from arena.trial import score
from hl.checkpoint import check, train
from hl.data import load, write
from hl.seg import confusion, metrics, segment_loss
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from openaerialai.tracks.common import restore, trainable
from openaerialai.tracks.prepare import digest, read

from .data import PANELS, data_folder

SEEDS = (42, 137, 2026)


def freeze_json(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f"Changed run identity: {path}. Use a new run ID.")
    else:
        write(path, value)


def make_model(root, panel, labels, method, deadline):
    key = PANELS[panel][0]
    net, width = encoder(root, key, deadline)
    if panel == "burn":
        net = Patches(net, panel)
    tune(net, method)
    decoder = (
        FP32Linear(width, len(labels))
        if key == "convnext_t"
        else head(width, len(labels), dense=panel == "burn")
    )
    return nn.Sequential(net, decoder).eval()


class Predictor:
    """One inference entry point for the panel's pinned task and input convention."""

    def __init__(self, root, bundle, panel, device, deadline):
        self.panel = panel
        self.device = torch.device(device)
        self.labels = bundle["labels"]
        path = Path(bundle["directory"]) / "best.safetensors"
        if panel != bundle["panel"] or digest(path) != bundle["sha256"]:
            raise ValueError("Unexpected bundle panel or fitted weights")
        self.model = make_model(root, panel, self.labels, bundle["method"], deadline)
        restore(self.model, load_file(str(path)))
        self.model.to(self.device).requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, x, *, output_size=None):
        burn = self.panel == "burn"
        if x.ndim != 4 or not len(x) or x.shape[1] != (6 if burn else 3):
            raise ValueError("Expected a nonempty NCHW batch with the panel's channels")
        size = x.shape[-2:]
        if burn:
            if not x.is_floating_point() or size not in ((224, 224), (512, 512)):
                raise ValueError(
                    "Expected 224 or 512 square HLS reflectance in six bands"
                )
            if size == (512, 512):
                x = F.interpolate(
                    x.float().nan_to_num().clamp(-1, 2),
                    224,
                    mode="bilinear",
                    align_corners=False,
                ).half()
            if not torch.isfinite(x).all():
                raise ValueError("Invalid prepared HLS reflectance")
        elif (
            x.dtype != torch.uint8 or size not in ((64, 64), (224, 224)) or output_size
        ):
            raise ValueError("Expected 64 or 224 square uint8 RGB")
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            z = self.model(x.to(self.device)).float()
        if burn:
            return F.interpolate(
                z, output_size or size, mode="bilinear", align_corners=False
            ).argmax(1)
        return z.softmax(1)


def split(root, panel, info, part):
    x, y = read(data_folder(root, panel), f"{panel}_{part}", info["files"][part])
    if (
        len(x) != len(y)
        or len(x) != info["counts"][("train", "validation", "test").index(part)]
    ):
        raise ValueError(f"Split membership mismatch: {panel}/{part}")
    if panel == "burn" and part == "test" and y.shape[1:] != (512, 512):
        raise ValueError("Burn Scars must be scored on the native test mask grid")
    return x, y


def fit(root, panel, info, method, seed, directory, deadline, device):
    directory.mkdir(parents=True, exist_ok=True)
    best = directory / "best.safetensors"
    meta = directory / "fit.json"
    if meta.exists():
        bundle = load(meta)
        if digest(best) != bundle["sha256"]:
            raise ValueError(f"Damaged fitted weights: {best}")
        return bundle

    x, y = split(root, panel, info, "train")
    vx, vy = split(root, panel, info, "validation")
    dense = panel == "burn"
    torch.manual_seed(seed)
    model = make_model(root, panel, info["labels"], method, deadline).to(device)
    batch = 4 if dense else 16
    frozen = method == "frozen"
    if frozen:
        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            features = []
            for images in (x, vx):
                parts = []
                for group in images.split(batch):
                    check(deadline)
                    parts.append(model[0](group.to(device)).float().cpu())
                features.append(torch.cat(parts))
            x, vx = features
        forward = model[1]
    else:
        forward = model

    config = dict(
        seed=seed,
        method=method,
        batch=batch if dense or not frozen else 128,
        epochs=12 if frozen else 5,
        head_lr=0.003,
        encoder_lr={"frozen": 0, "lora": 0.0003, "full": 0.00001}[method],
    )
    groups = [dict(params=model[1].parameters(), lr=config["head_lr"])]
    if not frozen:
        groups.append(
            dict(
                params=[p for p in model[0].parameters() if p.requires_grad],
                lr=config["encoder_lr"],
            )
        )
    optimizer = torch.optim.AdamW(groups, foreach=False)

    def loss(images, targets):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits = forward(images.to(device)).float()
        targets = targets.to(device, dtype=torch.long)
        return (
            segment_loss(logits, targets) if dense else F.cross_entropy(logits, targets)
        )

    @torch.no_grad()
    def validate():
        total = 0.0
        for images, targets in zip(vx.split(batch), vy.split(batch), strict=True):
            check(deadline)
            total += loss(images, targets).item() * len(images)
        return total / len(vy)

    result = train(
        model,
        optimizer,
        directory,
        deadline,
        config=config,
        count=len(y),
        device=device,
        loss_fn=lambda ids: loss(x[ids.cpu()], y[ids.cpu()]),
        validate=validate,
    )
    pending = best.with_suffix(".pending")
    save_file(trainable(model), str(pending))
    pending.replace(best)
    bundle = dict(
        result,
        panel=panel,
        labels=info["labels"],
        method=method,
        seed=seed,
        sha256=digest(best),
        base=info["base"],
        config=config,
    )
    write(meta, bundle)
    (directory / "resume.pt").unlink(missing_ok=True)
    return bundle


def measure(predict, x, y, deadline, batch):
    device = predict.device
    dense = predict.panel == "burn"
    output_size = y.shape[-2:] if dense else None

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    predict(x[: min(batch, 2)], output_size=output_size)
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    parts = []
    timings = []
    for images, targets in zip(x.split(batch), y.split(batch), strict=True):
        check(deadline)
        start = monotonic()
        out = predict(images, output_size=output_size).cpu()
        sync()
        timings.append((monotonic() - start) * 1000)
        if dense:
            out = torch.stack(
                [
                    confusion(p, t, len(predict.labels))
                    for p, t in zip(out, targets, strict=True)
                ]
            )
        parts.append(out)
    output = torch.cat(parts)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    if dense:
        result = metrics(output.sum(0), predict.labels)
        result["burn_iou"] = result["iou"]["burned"]
        paired = output.numpy()
    else:
        result = score(output, y.long(), predict.labels)
        paired = (output.argmax(1) == y).numpy()
    single = []
    for image in x[:32]:
        check(deadline)
        start = monotonic()
        predict(image[None], output_size=output_size).cpu()
        sync()
        single.append((monotonic() - start) * 1000)
    return dict(
        metrics=result,
        samples=len(x),
        batch=batch,
        peak_gpu_bytes=peak,
        ms_per_sample=sum(timings) / len(x),
        batch_ms_p50=float(np.median(timings)),
        batch_ms_p95=float(np.percentile(timings, 95)),
        single_samples=len(single),
        single_ms_p50=float(np.median(single)),
        single_ms_p95=float(np.percentile(single, 95)),
    ), paired


def paired_delta(candidate, reference):
    def point(samples):
        if candidate.ndim == 1:
            return samples.mean(axis=-1)
        matrix = samples.sum(axis=-3)
        hits = np.diagonal(matrix, axis1=-2, axis2=-1)
        unions = matrix.sum(axis=-1) + matrix.sum(axis=-2) - hits
        return np.sum(hits / np.maximum(unions, 1), axis=-1) / (unions > 0).sum(axis=-1)

    rng = np.random.default_rng(42)
    values = []
    for _ in range(20):
        indices = rng.integers(len(candidate), size=(100, len(candidate)))
        values.extend(point(candidate[indices]) - point(reference[indices]))
    return dict(
        delta=float(point(candidate) - point(reference)),
        ci95=np.percentile(values, [2.5, 97.5]).tolist(),
        unit="tile_or_image",
        reference="same_backbone_frozen",
        replicates=2000,
    )


def run(root, out, panels, seeds, reference, stage, deadline, source):
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("Choose an L4 or A100 GPU in Colab")
    out.mkdir(parents=True, exist_ok=True)
    freeze_json(
        out / "identity.json",
        dict(source=source, torch=str(torch.__version__), protocol=1),
    )
    entries = []
    for panel in panels:
        check(deadline)
        info = load(data_folder(root, panel) / (panel + ".flagship.json"))
        freeze_json(out / f"{panel}-data.json", info)
        for seed in seeds:
            variants = {}
            methods = {"candidate": PANELS[panel][1]}
            if reference:
                methods["reference"] = "frozen"
            for variant, method in methods.items():
                directory = out / panel / str(seed) / variant
                if stage == "evaluate":
                    bundle = load(directory / "fit.json")
                else:
                    print(f"Fit {panel} seed {seed} {variant} ({method})", flush=True)
                    bundle = fit(
                        root, panel, info, method, seed, directory, deadline, device
                    )
                if (
                    bundle["panel"],
                    bundle["seed"],
                    bundle["method"],
                    bundle["base"],
                    bundle["labels"],
                ) != (panel, seed, method, info["base"], info["labels"]):
                    raise ValueError("Fit identity does not match benchmark")
                variants[variant] = dict(
                    bundle, directory=directory.relative_to(out).as_posix()
                )
                gc.collect()
                torch.cuda.empty_cache()
            entries.append(dict(panel=panel, seed=seed, variants=variants))
    selection = dict(entries=entries, deployment_seed=42, reference=reference)
    scope = "-".join(
        [*panels, *(str(seed) for seed in seeds), "paired" if reference else "single"]
    )
    freeze_json(out / f"selection-{scope}.json", selection)
    if stage == "fit":
        print(
            "Private candidates fitted and locked. Run evaluate on the same settings.",
            flush=True,
        )
        return
    results = []
    for item in entries:
        panel, seed = item["panel"], item["seed"]
        output = (
            out / panel / str(seed) / ("paired.json" if reference else "candidate.json")
        )
        metadata = dict(
            panel=panel,
            seed=seed,
            fits=item["variants"],
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        )
        if output.exists():
            finished = load(output)
            if finished["fits"] != metadata["fits"]:
                raise ValueError("Existing benchmark refers to different weights")
            results.append(finished)
            continue
        info = load(out / f"{panel}-data.json")
        x, y = split(root, panel, info, "test")
        paired = {}
        for variant, bundle in item["variants"].items():
            print(f"Evaluate {panel} seed {seed} {variant}", flush=True)
            predict = Predictor(
                root,
                dict(bundle, directory=out / bundle["directory"]),
                panel,
                device,
                deadline,
            )
            metadata[variant], paired[variant] = measure(
                predict, x, y, deadline, 4 if panel == "burn" else 32
            )
            del predict
            torch.cuda.empty_cache()
        if reference:
            metadata["paired_delta"] = paired_delta(
                paired["candidate"], paired["reference"]
            )
        write(output, metadata)
        results.append(metadata)
    aggregate = {}
    for panel in panels:
        metric = "mean_iou" if panel == "burn" else "accuracy"
        scores = {
            str(r["seed"]): r["candidate"]["metrics"][metric]
            for r in results
            if r["panel"] == panel
        }
        aggregate[panel] = dict(
            metric=metric, by_seed=scores, mean=mean(scores.values())
        )
    summary = out / f"summary-{scope}.json"
    write(
        summary,
        dict(
            complete=True,
            protocol="public splits with flagship preprocessing",
            external_comparison_complete=False,
            aggregate=aggregate,
            results=results,
        ),
    )
    print(f"Private benchmark ready: {summary}", flush=True)
