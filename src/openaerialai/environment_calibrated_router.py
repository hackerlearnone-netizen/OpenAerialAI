"""Restricted preregistered calibration and routing experiment.

Exactly three frozen natural-cover experts; separately approved fixed
sample-disjoint splits from the original EuroSAT RGB ZIP. No higher
resolution, arbitrary inputs, operational inference or per-case outputs.
"""
from io import BytesIO
from math import log
from pathlib import Path
from random import Random
from time import monotonic
from typing import Any
from uuid import uuid4
import re
import zipfile

from . import environment_calibration_plan as cfg, environment_gpu_plan as data
from . import colab_suite_plan as suite_cfg, environment_router_plan as old_cfg
from . import environment_transfer as dino, environment_transfer_plan as dino_cfg
from . import environment_terramind as terra, environment_terramind_plan as terra_cfg
from . import environment_mobilenet as mobile, environment_mobilenet_plan as mobile_cfg
from .environment_artifacts import _coarse_split_sha256, test_split_sha256, validation_split_sha256
from .environment_calibration_math import (
    temperature_scale, select_temperature, probability_metrics, gate_features,
    correctness_targets, fit_gate,
)
from .environment_confirmatory import (
    _coarse_identity, _fresh_holdout, OLD_TEST_SHA256, OLD_VALIDATION_SHA256,
    exact_paired_pvalue,
)
from .environment_comparison import _read
from .environment_ensemble import _completed_report, _load_head, _soft_vote, _test_metrics
from .environment_gpu import _archive_identity, _candidate_label, _deadline_guard, _read_splits, _write_json_atomic
from .environment_runtime import require_terra_runtime
from .environment_threeway import _triple_vote


def _partitions(archive: Path, original: dict, reserved: tuple, torch: Any,
                Image: Any, deadline: float) -> dict:
    # Keep even an unrun v0.12 holdout reserved, so these studies never overlap.
    seen = {_coarse_identity(x) for xs, _ in original.values() for x in xs}
    seen.update(_coarse_identity(x) for x in reserved[0])
    groups = {name: [] for name in data.LABELS}
    parts = {name: ([], []) for name in cfg.PER_CLASS}
    total = sum(cfg.PER_CLASS.values())
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            label = _candidate_label(member.filename)
            if label is not None and not member.is_dir():
                if not 0 < member.file_size <= 256 * 1024:
                    raise ValueError("Unexpected source image size.")
                groups[label].append(member)
        for class_id, label in enumerate(data.LABELS):
            members = sorted(groups[label], key=lambda m: m.filename)
            Random(cfg.SEED + class_id).shuffle(members)
            accepted = 0
            bounds = []
            for name, size in cfg.PER_CLASS.items():
                bounds.extend([name] * size)
            for member in members:
                _deadline_guard(deadline)
                with Image.open(BytesIO(handle.read(member))) as im:
                    if im.format != "JPEG" or im.size != (64, 64):
                        raise ValueError("Unexpected original JPEG.")
                    rgb = im.convert("RGB").resize((data.IMAGE_SIZE, data.IMAGE_SIZE), Image.Resampling.BILINEAR)
                    x = torch.tensor(list(rgb.getdata()), dtype=torch.uint8)
                    x = x.reshape(data.IMAGE_SIZE, data.IMAGE_SIZE, 3).permute(2, 0, 1)
                ident = _coarse_identity(x)
                if ident in seen:
                    continue
                seen.add(ident)
                part = parts[bounds[accepted]]
                part[0].append(x)
                part[1].append(class_id)
                accepted += 1
                if accepted == total:
                    break
            if accepted != total:
                raise ValueError("Insufficient new coarse-distinct samples.")
    return {name: (torch.stack(xs), torch.tensor(ys, dtype=torch.long))
            for name, (xs, ys) in parts.items()}


def _scores(head: Any, features: Any, torch: Any, device: Any, deadline: float) -> Any:
    cap = max(cfg.PER_CLASS["test"], sum(cfg.PER_CLASS[n] for n in ("calibration", "router_train", "router_dev"))) * len(data.LABELS)
    if not 0 < len(features) <= cap:
        raise ValueError("Unexpected fixed study batch.")
    parts = []
    with torch.no_grad():
        for start in range(0, len(features), data.BATCH_SIZE):
            _deadline_guard(deadline)
            logits = head(features[start:start + data.BATCH_SIZE].to(device))
            parts.append(torch.nn.functional.log_softmax(logits.float(), dim=1).cpu())
    result = torch.cat(parts)
    if tuple(result.shape) != (len(features), len(data.LABELS)) or not torch.isfinite(result).all():
        raise ValueError("Invalid fixed study scores.")
    return result


def _expert_pass(expert, x: Any, reports: dict, torch: Any,
                 device: Any, deadline: float) -> tuple:
    name, module, plan, run_dir, weights = expert
    _deadline_guard(deadline)
    torch.cuda.synchronize(device)
    start = monotonic()
    encoder = (module._load_encoder(weights, torch, device, deadline) if name == "terramind"
               else module._load_encoder(weights, device, deadline))
    head = _load_head(run_dir, reports[name], plan, torch, device, deadline)
    features = module._encode_fixed_split(encoder, x, torch, device, deadline)
    values = _scores(head, features, torch, device, deadline)
    torch.cuda.synchronize(device)
    seconds = round(monotonic() - start, 3)
    del encoder, head, features
    torch.cuda.empty_cache()
    return values, seconds


def _pairs(scores: list, torch: Any) -> list:
    return [_soft_vote(scores[i], scores[j], torch) for i, j in cfg.PAIRS]


def _conditional(experts: tuple, x: Any, choices: Any, k: int, temperatures: dict,
                 reports: dict, torch: Any, device: Any, deadline: float) -> tuple:
    """Execute only chosen expert subsets on the fixed new test partition."""
    count = cfg.PER_CLASS["test"] * len(data.LABELS)
    if k not in (1, 2) or tuple(choices.shape) != (count,) or not ((choices >= 0) & (choices < 3)).all():
        raise ValueError("Invalid fixed routing choices.")
    memberships = choices[:, None] if k == 1 else torch.tensor(cfg.PAIRS, dtype=torch.long)[choices]
    mixture = torch.full((count, len(data.LABELS)), -float("inf"), dtype=torch.float32)
    calls = torch.zeros(count, dtype=torch.long)
    counts, seconds = {}, {}
    for idx, expert in enumerate(experts):
        name = expert[0]
        rows = torch.nonzero((memberships == idx).any(1), as_tuple=True)[0]
        counts[name] = len(rows)
        if len(rows) == 0:
            seconds[name] = 0.0
            continue
        raw, seconds[name] = _expert_pass(expert, x[rows], reports, torch, device, deadline)
        calibrated = temperature_scale(raw, temperatures[name], torch)
        mixture[rows] = torch.logaddexp(mixture[rows], calibrated)
        calls[rows] += 1
    if not (calls == k).all() or sum(counts.values()) != count * k:
        raise RuntimeError("Unexpected conditional expert calls.")
    result = mixture - log(k)
    if not torch.isfinite(result).all():
        raise RuntimeError("Nonfinite conditional scores.")
    return result, counts, seconds


def _old_gate_replay(root: Path, manifest: dict, reports: dict, features: Any,
                     dense: list, torch: Any) -> tuple:
    """Accuracy-only replay of the original gate, not a sparse speed measure."""
    stage = manifest["stages"]["router"]
    folder = (root / stage["directory"]).resolve()
    if stage.get("state") != "complete" or folder.parent != root:
        raise ValueError("Missing same-suite original router.")
    report, params = _read(folder / "report.json"), _read(folder / "router_parameters.json")
    if (report.get("experiment_id") != old_cfg.EXPERIMENT_ID
            or report.get("test_split_sha256") != OLD_TEST_SHA256
            or report.get("validation_split_sha256") != OLD_VALIDATION_SHA256
            or report.get("head_sha256") != {n: r["best_head_sha256"] for n, r in reports.items()}
            or params.get("experiment_id") != old_cfg.EXPERIMENT_ID
            or params.get("experts") != list(cfg.EXPERTS)
            or params.get("selected_epoch") != report.get("selected_epoch")):
        raise ValueError("Original router does not match trusted same-suite artifacts.")
    center, scale, w, b = (torch.tensor(params[n], dtype=torch.float32)
                           for n in ("feature_center", "feature_scale", "weight", "bias"))
    if (tuple(center.shape) != (6,) or tuple(scale.shape) != (6,)
            or tuple(w.shape) != (3, 6) or tuple(b.shape) != (3,)
            or not all(torch.isfinite(t).all() for t in (center, scale, w, b))
            or not (scale > 0).all()):
        raise ValueError("Invalid old router parameter shape.")
    choices = (((features - center) / scale) @ w.T + b).argmax(1)
    result = torch.stack(dense, dim=1)[torch.arange(len(features)), choices]
    return result, {n: int((choices == i).sum().item()) for i, n in enumerate(cfg.EXPERTS)}


def _metric(scores: Any, y: Any, torch: Any) -> dict:
    result = _test_metrics(scores, y, torch)
    result.update(probability_metrics(scores, y, torch))
    return result


def run_calibration_router(
    *, suite_dir: str | Path, archive_path: str | Path, dino_weight_folder: str | Path,
    terra_weight_folder: str | Path, mobile_weight_folder: str | Path,
    approval: str, approval_reference: str, reuse_approval: str, source_review: str,
    dino_review: str, terra_review: str, mobile_review: str, compute_units_checked: bool,
) -> Path:
    """One approved study, no automatic execution, training of backbones or deployment."""
    if approval != cfg.APPROVAL or reuse_approval != suite_cfg.REUSE_APPROVAL:
        raise PermissionError("Obtain separate specific calibration/router approval and reuse permission.")
    if (source_review != data.SOURCE_REVIEW or dino_review != dino_cfg.MODEL_REVIEW
            or terra_review != terra_cfg.MODEL_REVIEW or mobile_review != mobile_cfg.MODEL_REVIEW
            or not isinstance(approval_reference, str) or not approval_reference.strip()
            or len(approval_reference) > 200 or compute_units_checked is not True):
        raise PermissionError("Review all sources, units and actual owner approval.")
    started = monotonic()
    deadline = started + cfg.MAX_SECONDS
    root = Path(suite_dir).resolve()
    manifest = _read(root / "manifest.json")
    if manifest.get("suite_id") != suite_cfg.SUITE_ID or manifest.get("state") != "complete":
        raise ValueError("Only one reviewed complete suite is accepted.")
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
    if not any(re.search(r"\b" + kind + r"\b", gpu.upper()) for kind in data.SUPPORTED_GPU):
        raise RuntimeError("Unsupported GPU.")
    device = torch.device("cuda:0")
    archive = Path(archive_path)
    _archive_identity(archive, deadline)
    entries = (
        ("dinov2", dino, dino_cfg, Path(dino_weight_folder).resolve()),
        ("terramind", terra, terra_cfg, Path(terra_weight_folder).resolve()),
        ("mobilenet", mobile, mobile_cfg, Path(mobile_weight_folder).resolve()),
    )
    experts, reports = [], {}
    for name, module, plan, weights in entries:
        stage = manifest["stages"][name]
        folder = (root / stage["directory"]).resolve()
        if stage.get("state") != "complete" or folder.parent != root:
            raise ValueError("Invalid same-suite expert directory.")
        report = _completed_report(folder, plan, deadline)
        if (report["test_split_sha256"] != OLD_TEST_SHA256
                or report.get("validation_split_sha256") != OLD_VALIDATION_SHA256):
            raise ValueError("Original split differs from recorded exploratory benchmark.")
        module._weight_identity(weights, deadline)
        reports[name] = report
        experts.append((name, module, plan, folder, weights))
    experts = tuple(experts)

    original = _read_splits(archive, torch, Image, deadline)
    if (test_split_sha256(*original["test"], torch) != OLD_TEST_SHA256
            or validation_split_sha256(*original["validation"], torch) != OLD_VALIDATION_SHA256):
        raise ValueError("Original split reconstruction differs.")
    reserved = _fresh_holdout(archive, original, torch, Image, deadline)
    splits = _partitions(archive, original, reserved, torch, Image, deadline)
    del original, reserved
    digests = {n: _coarse_split_sha256(x, y, torch, cfg.PER_CLASS[n],
               ("openaerialai-calibration-router-v1-" + n + "\0").encode())
               for n, (x, y) in splits.items()}

    # Only non-test partitions are used for temperature and gate fitting.
    dev_names = ("calibration", "router_train", "router_dev")
    dev_x = torch.cat([splits[n][0] for n in dev_names])
    score_tables, dev_seconds = {}, {}
    for expert in experts:
        raw, dev_seconds[expert[0]] = _expert_pass(expert, dev_x, reports, torch, device, deadline)
        chunk_sizes = [len(splits[n][1]) for n in dev_names]
        score_tables[expert[0]] = dict(zip(dev_names, raw.split(chunk_sizes)))
    del dev_x
    temperatures, calibration = {}, {}
    for name in cfg.EXPERTS:
        temperatures[name], calibration[name] = select_temperature(
            score_tables[name]["calibration"], splits["calibration"][1], torch,
        )
    fitted = {}
    for k in (1, 2):
        targets = {}
        for split in ("router_train", "router_dev"):
            values = [temperature_scale(score_tables[n][split], temperatures[n], torch) for n in cfg.EXPERTS]
            targets[split] = correctness_targets(values if k == 1 else _pairs(values, torch),
                                                  splits[split][1], torch)
        fitted[k] = fit_gate(
            gate_features(splits["router_train"][0], "router_train", torch), targets["router_train"],
            gate_features(splits["router_dev"][0], "router_dev", torch), targets["router_dev"],
            cfg.SEED + k, torch, deadline,
        )
    del score_tables
    for name in dev_names:
        del splits[name]

    # Choices fixed before any held-out expert outputs. Gate uses only six
    # coarse nonspatial values; the test labels are used only for metrics.
    x, y = splits["test"]
    features = gate_features(x, "test", torch)
    with torch.no_grad():
        choices = {k: gate((features - center) / scale).argmax(1)
                   for k, (gate, center, scale, _, _) in fitted.items()}
    dense, dense_seconds = [], {}
    for expert in experts:
        raw, dense_seconds[expert[0]] = _expert_pass(expert, x, reports, torch, device, deadline)
        dense.append(raw)
    calibrated = [temperature_scale(raw, temperatures[name], torch) for name, raw in zip(cfg.EXPERTS, dense)]
    results = {"fixed_triple": _triple_vote(*dense, torch), "calibrated_triple": _triple_vote(*calibrated, torch)}
    for i, n in enumerate(cfg.EXPERTS):
        results[n] = dense[i]
        results[n + "_calibrated"] = calibrated[i]
    old, replay_counts = _old_gate_replay(root, manifest, reports, features, dense, torch)
    results["original_top1_replay"] = old
    route_counts, route_seconds = {}, {}
    for k in (1, 2):
        name = f"calibrated_top{k}"
        results[name], route_counts[name], route_seconds[name] = _conditional(
            experts, x, choices[k], k, temperatures, reports, torch, device, deadline,
        )
    metrics = {name: _metric(values, y, torch) for name, values in results.items()}
    reference = metrics["fixed_triple"]
    deltas = {
        name: {
            "accuracy_pp": 100 * (item["accuracy"] - reference["accuracy"]),
            "macro_f1_pp": 100 * (item["macro_f1"] - reference["macro_f1"]),
            "cross_entropy_delta": item["cross_entropy"] - reference["cross_entropy"],
            "ece_delta": item["ece_10_bins"] - reference["ece_10_bins"],
        }
        for name, item in metrics.items() if name != "fixed_triple"
    }
    a = results["calibrated_top2"].argmax(1) == y
    b = results["fixed_triple"].argmax(1) == y
    a_only = int((a & ~b).sum().item())
    b_only = int((b & ~a).sum().item())
    paired = {
        "top2_only_correct": a_only, "triple_only_correct": b_only,
        "both_correct": int((a & b).sum().item()), "both_wrong": int((~a & ~b).sum().item()),
        "accuracy_delta_pp": 100 * (a_only - b_only) / len(y),
        "exact_two_sided_pvalue": exact_paired_pvalue(a_only, b_only),
    }
    _deadline_guard(deadline)
    output = root / f"calibration-router-{uuid4()}"
    output.mkdir(exist_ok=False)
    _write_json_atomic(output / "report.json", {
        "schema": "openaerialai/environment-calibration-router-report/1",
        "proposal": cfg.proposal(), "approval_reference": approval_reference,
        "gpu": gpu, "runtime": {**runtime, "torch": str(torch.__version__), "transformers": version("transformers")},
        "split_sha256": digests, "head_sha256": {n: r["best_head_sha256"] for n, r in reports.items()},
        "temperatures": temperatures, "calibration_nll": calibration,
        "router_selected_epochs": {f"top{k}": value[3] for k, value in fitted.items()},
        "metrics": metrics, "deltas_vs_fixed_triple": deltas, "primary_paired_top2_vs_triple": paired,
        "new_gate_development_history": {f"top{k}": value[4] for k, value in fitted.items()},
        "aggregate_routing_counts": {**route_counts, "original_top1_replay": replay_counts},
        "expert_sample_calls": {"fixed_triple": 3 * len(y), "calibrated_top1": len(y),
                                "calibrated_top2": 2 * len(y)},
        "expert_load_and_pass_seconds": {"development": dev_seconds, "dense": dense_seconds, **route_seconds},
        "elapsed_seconds": round(monotonic() - started, 3),
        "limitations": [
            "No new backbone/head training, no higher resolution or external imagery.",
            "Sample-disjoint within one archive, not geographically independent.",
            "Paired p-value assumes independent pairs; geographic correlation may violate that.",
            "Old router replay uses dense scores, not measured sparse execution time.",
            "Times exclude gate and fusion overhead; no production latency/billing claim.",
            "Temperature scaling does not change a single expert's argmax or guarantee better ensemble accuracy.",
            "Do not choose or tune another model using the new test outcomes.",
        ],
    })
    return output
