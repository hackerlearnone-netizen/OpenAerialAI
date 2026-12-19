"""Approval-gated EuroSATSpatial coarse natural-cover research comparison.

New heads, calibration and gates are trained only in the published train
and validation regions. No random-pilot weights, arbitrary geography,
geographic coordinates, per-case outputs or deployment interfaces.
"""
from math import isfinite, log
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any
from uuid import uuid4
import re

from . import environment_spatial_plan as cfg, environment_gpu_plan as data
from . import environment_calibration_plan as cal_cfg
from . import environment_transfer as dino, environment_transfer_plan as dino_cfg
from . import environment_terramind as terra, environment_terramind_plan as terra_cfg
from . import environment_mobilenet as mobile, environment_mobilenet_plan as mobile_cfg
from .environment_artifacts import _coarse_split_sha256, head_sha256
from .environment_calibration_math import (
    temperature_scale, select_temperature, probability_metrics, gate_features,
    correctness_targets, fit_gate,
)
from .environment_calibrated_router import _scores, _pairs
from .environment_ensemble import _soft_vote, _test_metrics
from .environment_gpu import (
    _archive_identity, _deadline_guard, _write_json_atomic, _model, _evaluate,
)
from .environment_runtime import require_terra_runtime
from .environment_spatial_data import read_spatial_manifests, read_spatial_partitions
from .environment_threeway import _triple_vote
from .environment_training_common import fit_fixed_head


def _fit_cnn(splits: dict, torch: Any, device: Any, deadline: float) -> tuple:
    """Original small scratch control with only spatial train/validation data."""
    torch.manual_seed(data.SEED)
    torch.cuda.manual_seed_all(data.SEED)
    shuffle = torch.Generator().manual_seed(data.SEED)
    model = _model(torch.nn).to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    x, y = splits["train"]
    best, best_loss, best_epoch, history = None, float("inf"), 0, []
    for epoch in range(1, data.MAX_EPOCHS + 1):
        _deadline_guard(deadline)
        model.train()
        order = torch.randperm(len(y), generator=shuffle)
        total_loss = 0.0
        for start in range(0, len(y), data.BATCH_SIZE):
            _deadline_guard(deadline)
            idx = order[start:start + data.BATCH_SIZE]
            xb = x[idx].to(device=device, dtype=torch.float32) / 255
            yb = y[idx].to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite spatial CNN loss.")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
        val = _evaluate(model, *splits["head_validation"], torch, device, loss_fn, deadline)
        history.append({"epoch": epoch, "train_cross_entropy": total_loss / len(y), "validation": val})
        if not isfinite(val["cross_entropy"]):
            raise ArithmeticError("Nonfinite spatial CNN validation loss.")
        if val["cross_entropy"] < best_loss:
            best_loss, best_epoch = val["cross_entropy"], epoch
            best = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
    if best is None or not all(torch.isfinite(v).all() for v in best.values()):
        raise RuntimeError("No finite selected spatial CNN.")
    model.load_state_dict(best, strict=True)
    model.eval()
    model.requires_grad_(False)
    return model.cpu(), best_epoch, history


def _encoder(name, module, weights, torch, device, deadline):
    if name == "terramind":
        return module._load_encoder(weights, torch, device, deadline)
    return module._load_encoder(weights, device, deadline)


def _test_pass(expert, head, x, torch, device, deadline):
    name, module, _, weights = expert
    _deadline_guard(deadline)
    torch.cuda.synchronize(device)
    began = monotonic()
    enc = _encoder(name, module, weights, torch, device, deadline)
    head.to(device)
    features = module._encode_fixed_split(enc, x, torch, device, deadline)
    scores = _scores(head, features, torch, device, deadline)
    torch.cuda.synchronize(device)
    elapsed = round(monotonic() - began, 3)
    head.cpu()
    del enc, features
    torch.cuda.empty_cache()
    return scores, elapsed


def _conditional(experts, heads, x, choices, k, temperatures, torch, device, deadline):
    count = cfg.PER_CLASS["test"] * len(data.LABELS)
    if k not in (1, 2) or tuple(choices.shape) != (count,) or not ((choices >= 0) & (choices < 3)).all():
        raise ValueError("Unexpected spatial test routing.")
    memberships = choices[:, None] if k == 1 else torch.tensor(cal_cfg.PAIRS, dtype=torch.long)[choices]
    mixture = torch.full((count, len(data.LABELS)), -float("inf"), dtype=torch.float32)
    calls = torch.zeros(count, dtype=torch.long)
    counts, timing = {}, {}
    for i, expert in enumerate(experts):
        name = expert[0]
        rows = torch.nonzero((memberships == i).any(1), as_tuple=True)[0]
        counts[name] = len(rows)
        if not len(rows):
            timing[name] = 0.0
            continue
        raw, timing[name] = _test_pass(expert, heads[name], x[rows], torch, device, deadline)
        matrix = temperature_scale(raw, temperatures[name], torch)
        mixture[rows] = torch.logaddexp(mixture[rows], matrix)
        calls[rows] += 1
    if not (calls == k).all() or sum(counts.values()) != count * k:
        raise RuntimeError("Unexpected spatial conditional call count.")
    scores = mixture - log(k)
    if not torch.isfinite(scores).all():
        raise RuntimeError("Nonfinite spatial routing scores.")
    return scores, counts, timing


def _all_metrics(scores, y, torch):
    m = _test_metrics(scores, y, torch)
    m.update(probability_metrics(scores, y, torch))
    return m


def _prepare_spatial(
    *, archive_path: str | Path, split_folder: str | Path,
    dino_weight_folder: str | Path, terra_weight_folder: str | Path,
    mobile_weight_folder: str | Path, deadline: float,
    approval_reference: str, split_review: str,
    source_review: str, dino_review: str, terra_review: str, mobile_review: str,
    compute_units_checked: bool,
) -> tuple:
    if split_review != cfg.SPLIT_REVIEW:
        raise PermissionError("Review the published spatial split.")
    if (source_review != data.SOURCE_REVIEW or dino_review != dino_cfg.MODEL_REVIEW
            or terra_review != terra_cfg.MODEL_REVIEW or mobile_review != mobile_cfg.MODEL_REVIEW
            or not isinstance(approval_reference, str) or not approval_reference.strip()
            or len(approval_reference) > 200 or compute_units_checked is not True):
        raise PermissionError("Review terms, all sources, units and actual owner approval.")
    archive = Path(archive_path)
    _archive_identity(archive, deadline)
    regions, identities = read_spatial_manifests(Path(split_folder), deadline)
    experts = (
        ("dinov2", dino, dino_cfg, Path(dino_weight_folder).resolve()),
        ("terramind", terra, terra_cfg, Path(terra_weight_folder).resolve()),
        ("mobilenet", mobile, mobile_cfg, Path(mobile_weight_folder).resolve()),
    )
    for _, module, _, weights in experts:
        module._weight_identity(weights, deadline)
    import torch
    from PIL import Image
    from importlib.metadata import version
    from packaging.version import Version
    if Version(str(torch.__version__).split("+")[0]) < Version("2.6.0"):
        raise RuntimeError("Require reviewed PyTorch 2.6+.")
    runtime = require_terra_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("Require one reviewed L4 or A100.")
    gpu = torch.cuda.get_device_name(0)
    if not any(re.search(r"\b" + k + r"\b", gpu.upper()) for k in data.SUPPORTED_GPU):
        raise RuntimeError("Unsupported GPU.")
    device = torch.device("cuda:0")
    return archive, regions, identities, experts, torch, Image, runtime, gpu, device


def run_spatial_study(
    *, archive_path: str | Path, split_folder: str | Path,
    dino_weight_folder: str | Path, terra_weight_folder: str | Path,
    mobile_weight_folder: str | Path, output_root: str | Path,
    approval: str, approval_reference: str, split_review: str,
    source_review: str, dino_review: str, terra_review: str, mobile_review: str,
    compute_units_checked: bool,
) -> Path:
    """New geographically partitioned heads; no test-driven model selection."""
    if approval != cfg.APPROVAL or split_review != cfg.SPLIT_REVIEW:
        raise PermissionError("Obtain specific approval and review of the exact published spatial splits.")
    from importlib.metadata import version
    began = monotonic()
    deadline = began + cfg.MAX_SECONDS
    archive, regions, identities, experts, torch, Image, runtime, gpu, device = _prepare_spatial(
        archive_path=archive_path, split_folder=split_folder, deadline=deadline,
        dino_weight_folder=dino_weight_folder, terra_weight_folder=terra_weight_folder,
        mobile_weight_folder=mobile_weight_folder, approval_reference=approval_reference,
        split_review=split_review, source_review=source_review, dino_review=dino_review,
        terra_review=terra_review, mobile_review=mobile_review, compute_units_checked=compute_units_checked,
    )
    # Validate feasibility and all published memberships before training.
    splits = read_spatial_partitions(archive, regions, torch, Image, deadline)
    del regions
    split_hashes = {n: _coarse_split_sha256(x, y, torch, cfg.PER_CLASS[n],
                         ("openaerialai-spatial-v1-" + n + "\0").encode())
                    for n, (x, y) in splits.items()}
    output = Path(output_root).resolve() / f"eurosat-spatial-{uuid4()}"
    output.mkdir(parents=True, exist_ok=False)
    _write_json_atomic(output / "proposal.json", {"proposal": cfg.proposal(), "approval_reference": approval_reference,
        "split_manifest_identities": identities, "split_sha256": split_hashes})

    heads, head_info, scores_by_name, train_seconds = {}, {}, {}, {}
    dev_names = ("calibration", "router_train", "router_dev")
    dev_x = torch.cat([splits[n][0] for n in dev_names])
    chunk_sizes = [len(splits[n][1]) for n in dev_names]
    try:
        cnn, cnn_epoch, cnn_history = _fit_cnn(splits, torch, device, deadline)
        for name, module, plan, weights in experts:
            _deadline_guard(deadline)
            torch.cuda.synchronize(device)
            start = monotonic()
            torch.manual_seed(data.SEED)
            torch.cuda.manual_seed_all(data.SEED)
            shuffle = torch.Generator().manual_seed(data.SEED)
            encoder = _encoder(name, module, weights, torch, device, deadline)
            xt = module._encode_fixed_split(encoder, splits["train"][0], torch, device, deadline)
            xv = module._encode_fixed_split(encoder, splits["head_validation"][0], torch, device, deadline)
            # Distinct checkpoint identity: never re-use old random-run heads.
            spatial_head_plan = SimpleNamespace(
                EXPERIMENT_ID=f"{cfg.EXPERIMENT_ID}-{name}-linear",
                MODEL_ID=plan.MODEL_ID, MODEL_SHA256=plan.MODEL_SHA256,
                FEATURE_SIZE=plan.FEATURE_SIZE, HEAD_EPOCHS=plan.HEAD_EPOCHS, HEAD_LR=plan.HEAD_LR,
            )
            folder = output / name
            folder.mkdir(exist_ok=False)
            head, epoch, _ = fit_fixed_head(
                plan=spatial_head_plan, x_train=xt, y_train=splits["train"][1],
                x_val=xv, y_val=splits["head_validation"][1],
                torch=torch, device=device, shuffle=shuffle, output=folder, deadline=deadline,
            )
            # Only validation-region data contribute to temperatures/gates.
            df = module._encode_fixed_split(encoder, dev_x, torch, device, deadline)
            raw = _scores(head, df, torch, device, deadline)
            scores_by_name[name] = dict(zip(dev_names, raw.split(chunk_sizes)))
            heads[name] = head.cpu()
            head_info[name] = {"selected_epoch": epoch, "sha256": head_sha256(folder / "best_head.pt", deadline),
                               "backbone_sha256": plan.MODEL_SHA256}
            torch.cuda.synchronize(device)
            train_seconds[name] = round(monotonic() - start, 3)
            del encoder, xt, xv, df
            torch.cuda.empty_cache()
        del dev_x
        temps, calibration = {}, {}
        for name in cal_cfg.EXPERTS:
            temps[name], calibration[name] = select_temperature(
                scores_by_name[name]["calibration"], splits["calibration"][1], torch, spatial=True,
            )
        fitted = {}
        for k in (1, 2):
            targets = {}
            for split in ("router_train", "router_dev"):
                values = [temperature_scale(scores_by_name[n][split], temps[n], torch) for n in cal_cfg.EXPERTS]
                targets[split] = correctness_targets(values if k == 1 else _pairs(values, torch),
                                                      splits[split][1], torch)
            fitted[k] = fit_gate(
                gate_features(splits["router_train"][0], "router_train", torch, spatial=True),
                targets["router_train"],
                gate_features(splits["router_dev"][0], "router_dev", torch, spatial=True),
                targets["router_dev"], cfg.SEED + k, torch, deadline, spatial=True,
            )
        # Every model, temperature and gate is now frozen. The test images
        # have not entered any model or selection procedure until this point.
        del scores_by_name
        x, y = splits["test"]
        del splits
        features = gate_features(x, "test", torch, spatial=True)
        with torch.no_grad():
            choices = {k: gate((features - center) / scale).argmax(1)
                       for k, (gate, center, scale, _, _) in fitted.items()}
        cnn.to(device)
        cnn_raw = []
        with torch.no_grad():
            for start in range(0, len(y), data.BATCH_SIZE):
                _deadline_guard(deadline)
                batch = x[start:start+data.BATCH_SIZE].to(device=device, dtype=torch.float32) / 255
                cnn_raw.append(torch.nn.functional.log_softmax(cnn(batch), dim=1).cpu())
        results = {"cnn_from_scratch": torch.cat(cnn_raw)}
        del cnn, cnn_raw
        torch.cuda.empty_cache()
        dense, dense_seconds = [], {}
        for expert in experts:
            name = expert[0]
            raw, dense_seconds[name] = _test_pass(expert, heads[name], x, torch, device, deadline)
            dense.append(raw)
        calibrated = [temperature_scale(raw, temps[n], torch) for n, raw in zip(cal_cfg.EXPERTS, dense)]
        for i, name in enumerate(cal_cfg.EXPERTS):
            results[name] = dense[i]
            results[name + "_calibrated"] = calibrated[i]
        results["fixed_dual"] = _soft_vote(dense[0], dense[1], torch)
        results["fixed_triple"] = _triple_vote(*dense, torch)
        results["calibrated_triple"] = _triple_vote(*calibrated, torch)
        counts, sparse_seconds = {}, {}
        for k in (1, 2):
            name = f"calibrated_top{k}"
            results[name], counts[name], sparse_seconds[name] = _conditional(
                experts, heads, x, choices[k], k, temps, torch, device, deadline,
            )
        metrics = {name: _all_metrics(raw, y, torch) for name, raw in results.items()}
        ref = metrics["fixed_triple"]
        deltas = {name: {"accuracy_pp": 100 * (m["accuracy"] - ref["accuracy"]),
                         "macro_f1_pp": 100 * (m["macro_f1"] - ref["macro_f1"])}
                  for name, m in metrics.items() if name != "fixed_triple"}
        _deadline_guard(deadline)
        _write_json_atomic(output / "report.json", {
            "schema": "openaerialai/environment-spatial-report/1", "proposal": cfg.proposal(),
            "gpu": gpu, "runtime": {**runtime, "torch": str(torch.__version__), "transformers": version("transformers")},
            "split_manifest_identities": identities, "split_sha256": split_hashes,
            "head_artifacts": head_info, "cnn_selected_epoch": cnn_epoch, "cnn_history": cnn_history,
            "temperatures": temps, "calibration_nll": calibration,
            "router_selected_epochs": {f"top{k}": v[3] for k, v in fitted.items()},
            "router_development_history": {f"top{k}": v[4] for k, v in fitted.items()},
            "metrics": metrics, "deltas_vs_fixed_triple": deltas, "aggregate_routing_counts": counts,
            "expert_sample_calls": {"fixed_triple": 3 * len(y), "calibrated_top1": len(y), "calibrated_top2": 2 * len(y)},
            "expert_load_and_pass_seconds": {"train_and_validation": train_seconds, "dense_test": dense_seconds,
                                             **sparse_seconds},
            "elapsed_seconds": round(monotonic() - began, 3),
            "limitations": [
                "Geographic regions follow the published longitude-based split; exact boundary distance is not verified.",
                "All models newly fitted on spatial training/validation; frozen backbone pretraining geography is unknown.",
                "Spatial evaluation is within EuroSAT and balanced, not a global external-dataset benchmark.",
                "Older random experiments may have included samples or nearby areas from these regions; project-level novelty is not guaranteed.",
                "Different test sizes/compositions make comparisons to earlier random results descriptive, not causal geography effects.",
                "No geographic buffer or spatial dependence correction; no operational inference or per-case results.",
                "Expert-pass times omit gate and fusion overhead, not real billing.",
            ],
        })
    except BaseException:
        (output / "status.txt").write_text("Stopped; do not retry without approval.\n", encoding="utf-8")
        raise
    (output / "status.txt").write_text("Spatial study complete; review aggregate metrics and usage.\n", encoding="utf-8")
    return output
