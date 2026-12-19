"""Restricted research-only, learned top-1 routing for coarse natural cover.

Only the original fixed EuroSAT RGB pilot can be used. Six nonspatial
summary values feed a small CPU router; fixed frozen experts are used on
validation to train it. On the fixed test split, exactly one expert is
evaluated per sample. No arbitrary input, deployment API, object-level
outputs, saved per-image routing, images, or external downloads.
"""
from pathlib import Path
import re
from time import monotonic
from typing import Any
from uuid import uuid4

from .environment_runtime import require_terra_runtime
from . import environment_gpu_plan as data
from . import environment_router_plan as cfg
from . import environment_threeway_plan as reference_cfg
from . import environment_transfer_plan as dino_cfg
from . import environment_terramind_plan as terra_cfg
from . import environment_mobilenet_plan as mobile_cfg
from . import environment_transfer as dino
from . import environment_terramind as terra
from . import environment_mobilenet as mobile
from .environment_artifacts import test_split_sha256, validation_split_sha256
from .environment_ensemble import _completed_report, _load_head, _head_log_probs, _test_metrics
from .environment_comparison import _read, _number
from .environment_gpu import _archive_identity, _deadline_guard, _read_splits, _write_json_atomic


def _gate_features(x: Any, torch: Any) -> Any:
    """Six global values, no spatial, temporal or geographic features."""
    expected = data.VALIDATION_PER_CLASS * len(data.LABELS)
    if (tuple(x.shape) != (expected, 3, data.IMAGE_SIZE, data.IMAGE_SIZE)
            or x.dtype != torch.uint8 or x.device.type != "cpu"):
        raise ValueError("Expected only the complete fixed coarse split.")
    pixels = x.to(dtype=torch.float32) / 255.0
    return torch.cat([pixels.mean(dim=(2, 3)), pixels.std(dim=(2, 3), unbiased=False)], dim=1)


def _gate_split_indices(y: Any, torch: Any) -> tuple[Any, Any]:
    if cfg.GATE_TRAIN_PER_CLASS + cfg.GATE_DEV_PER_CLASS != data.VALIDATION_PER_CLASS:
        raise RuntimeError("Gate split does not match the preregistered validation count.")
    train, dev = [], []
    for i in range(len(data.LABELS)):
        idx = torch.nonzero(y == i, as_tuple=True)[0]
        if len(idx) != data.VALIDATION_PER_CLASS:
            raise ValueError("Invalid validation class count.")
        train.append(idx[:cfg.GATE_TRAIN_PER_CLASS])
        dev.append(idx[cfg.GATE_TRAIN_PER_CLASS:])
    return torch.cat(train), torch.cat(dev)


def _fit_gate(x: Any, y: Any, expert_log_probs: list, torch: Any, deadline: float) -> tuple:
    """Fit only on the existing validation split, never on the test set."""
    features = _gate_features(x, torch)
    if len(expert_log_probs) != len(cfg.EXPERTS):
        raise ValueError("Expected three fixed validation prediction arrays.")
    stack = torch.stack(expert_log_probs, dim=0)
    if tuple(stack.shape) != (len(cfg.EXPERTS), len(y), len(data.LABELS)):
        raise ValueError("Unexpected validation prediction shape.")
    # Fixed supervision: the expert with the largest true-class log-probability.
    # Torch argmax resolves ties by the first listed expert.
    targets = stack[:, torch.arange(len(y)), y].argmax(dim=0)
    train_idx, dev_idx = _gate_split_indices(y, torch)
    center = features[train_idx].mean(dim=0)
    scale = features[train_idx].std(dim=0, unbiased=False).clamp_min(1e-6)
    normalized = (features - center) / scale
    torch.manual_seed(data.SEED)
    gate = torch.nn.Linear(cfg.GATE_FEATURES, len(cfg.EXPERTS), device="cpu", dtype=torch.float32)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=cfg.GATE_LR)
    criterion = torch.nn.CrossEntropyLoss()
    best_state, best_loss, best_epoch = None, float("inf"), 0
    history = []
    for epoch in range(1, cfg.GATE_EPOCHS + 1):
        _deadline_guard(deadline)
        gate.train()
        optimizer.zero_grad()
        train_loss = criterion(gate(normalized[train_idx]), targets[train_idx])
        train_loss.backward()
        optimizer.step()
        gate.eval()
        with torch.no_grad():
            logits = gate(normalized[dev_idx])
            dev_loss = criterion(logits, targets[dev_idx]).item()
            dev_agreement = (logits.argmax(1) == targets[dev_idx]).float().mean().item()
        history.append({"epoch": epoch, "train_oracle_cross_entropy": float(train_loss.item()),
                        "dev_oracle_cross_entropy": float(dev_loss), "dev_oracle_agreement": float(dev_agreement)})
        if dev_loss < best_loss:
            best_state = {key: value.detach().clone() for key, value in gate.state_dict().items()}
            best_loss, best_epoch = dev_loss, epoch
    if best_state is None:
        raise RuntimeError("No completed router epoch; stop without a retry.")
    gate.load_state_dict(best_state, strict=True)
    gate.requires_grad_(False)
    gate.eval()
    return gate, center, scale, best_epoch, history


def _routed_subset_log_probs(head: Any, features: Any, torch: Any, device: Any,
                             deadline: float) -> Any:
    """Internal nonempty routed portion of the fixed coarse test set."""
    if not 0 < len(features) <= data.TEST_PER_CLASS * len(data.LABELS):
        raise ValueError("Unexpected routed subset size.")
    parts = []
    with torch.no_grad():
        for start in range(0, len(features), data.BATCH_SIZE):
            _deadline_guard(deadline)
            logits = head(features[start:start + data.BATCH_SIZE].to(device))
            parts.append(torch.nn.functional.log_softmax(logits.float(), dim=1).cpu())
    result = torch.cat(parts)
    if tuple(result.shape) != (len(features), len(data.LABELS)) or not torch.isfinite(result).all():
        raise ValueError("Unexpected routed probabilities.")
    return result


def _reference_report(run_dir: Path, reports: dict, split_hash: str, archive_hash: str) -> dict:
    status = run_dir / "status.txt"
    if (not status.is_file() or status.stat().st_size > 1024
            or status.read_text(encoding="utf-8").strip()
            != "Evaluation complete; review aggregate metrics and usage."):
        raise ValueError("Use the completed trusted five-way evaluation directory.")
    ref = _read(run_dir / "report.json")
    expected = {
        "schema": "openaerialai/environment-threeway-report/1",
        "experiment_id": reference_cfg.EXPERIMENT_ID,
        "source": data.ARCHIVE_RECORD, "archive_md5": archive_hash,
        "test_split_sha256": split_hash, "labels": list(data.LABELS),
        "source_image_size": data.IMAGE_SIZE, "new_trainable_parameters": 0,
        "head_sha256": {name: reports[name]["best_head_sha256"] for name in cfg.EXPERTS},
        "model_weight_sha256": {
            "dinov2": dino_cfg.MODEL_SHA256, "terramind": terra_cfg.MODEL_SHA256,
            "mobilenet": mobile_cfg.MODEL_SHA256,
        },
        "fixed_dual_weights": [0.5, 0.5],
        "fixed_triple_weights": [1/3, 1/3, 1/3],
    }
    if any(ref.get(key) != value for key, value in expected.items()):
        raise ValueError("Dense reference does not match these exact experts and test split.")
    if not isinstance(ref.get("gpu"), str) or not ref["gpu"]:
        raise ValueError("Missing dense reference GPU metadata.")
    return ref


def _reference_scores(ref: dict) -> dict:
    scores = ref.get("test")
    if not isinstance(scores, dict):
        raise ValueError("Missing dense evaluation metrics.")
    result = {}
    for name in (*cfg.EXPERTS, "fixed_dual", "fixed_triple"):
        item = scores.get(name)
        if not isinstance(item, dict) or item.get("sample_count") != data.TEST_PER_CLASS * len(data.LABELS):
            raise ValueError("Missing fixed held-out reference metrics.")
        result[name] = {
            "sample_count": item["sample_count"],
            "accuracy": _number(item.get("accuracy"), "reference accuracy", maximum=1),
            "macro_f1": _number(item.get("macro_f1"), "reference macro F1", maximum=1),
            "cross_entropy": _number(item.get("cross_entropy"), "reference cross entropy"),
        }
    return result


def run_environment_router_pilot(
    *, archive_path: str | Path, dino_weight_folder: str | Path,
    terra_weight_folder: str | Path, mobile_weight_folder: str | Path,
    dino_run_dir: str | Path, terra_run_dir: str | Path, mobile_run_dir: str | Path,
    reference_run_dir: str | Path, approval: str, source_review: str,
    dino_review: str, terra_review: str, mobile_review: str, artifact_review: str,
    approval_reference: str, compute_units_checked: bool, output_root: str | Path,
) -> Path:
    """One separately approved, fixed environmental router study."""
    cfg.validate_approval(
        approval, source_review, dino_review, terra_review, mobile_review,
        artifact_review, approval_reference, compute_units_checked,
    )
    started = monotonic()
    deadline = started + cfg.MAX_SECONDS
    import torch
    from PIL import Image, __version__ as pillow_version
    from importlib.metadata import version
    from packaging.version import Version

    if Version(str(torch.__version__).split("+")[0]) < Version("2.6.0"):
        raise RuntimeError("Require reviewed PyTorch 2.6+ for local weights-only loading.")
    terra_runtime = require_terra_runtime()
    terra_version, torchgeo_version, timm_version = (
        terra_runtime["terratorch"], terra_runtime["torchgeo"], terra_runtime["timm"],
    )
    transformers_version = version("transformers")
    if not torch.cuda.is_available():
        raise RuntimeError("Select approved L4 or A100; no CPU expert fallback.")
    gpu = torch.cuda.get_device_name(0)
    if not any(re.search(r"\b" + name + r"\b", gpu.upper()) for name in data.SUPPORTED_GPU):
        raise RuntimeError(f"Unsupported GPU: {gpu}")
    device = torch.device("cuda:0")
    output = Path(output_root) / f"eurosat-router-{uuid4()}"
    output.mkdir(parents=True, exist_ok=False)
    _write_json_atomic(output / "proposal.json", {
        "proposal": cfg.proposal(), "approval_reference": approval_reference,
        "gpu": gpu, "torch_version": str(torch.__version__),
        "pillow_version": pillow_version, "terratorch_version": terra_version, "torchgeo_version": torchgeo_version,
        "timm_version": timm_version, "transformers_version": transformers_version,
        "cuda_version": torch.version.cuda,
    })
    try:
        archive = Path(archive_path)
        archive_hash = _archive_identity(archive, deadline)
        experts = (
            ("dinov2", dino, dino_cfg, Path(dino_run_dir), Path(dino_weight_folder).resolve()),
            ("terramind", terra, terra_cfg, Path(terra_run_dir), Path(terra_weight_folder).resolve()),
            ("mobilenet", mobile, mobile_cfg, Path(mobile_run_dir), Path(mobile_weight_folder).resolve()),
        )
        reports = {}
        for name, module, plan, run_dir, weights in experts:
            report = _completed_report(run_dir, plan, deadline)
            if not isinstance(report.get("validation_split_sha256"), str):
                raise ValueError("Use completed expert reports with the 0.13.0 validation digest.")
            reports[name] = report
            module._weight_identity(weights, deadline)
        splits = _read_splits(archive, torch, Image, deadline)
        x_val, y_val = splits["validation"]
        x_test, y_test = splits["test"]
        del splits
        val_hash = validation_split_sha256(x_val, y_val, torch)
        split_hash = test_split_sha256(x_test, y_test, torch)
        if any(item["test_split_sha256"] != split_hash or item["validation_split_sha256"] != val_hash
               for item in reports.values()):
            raise ValueError("Completed runs differ from the fixed ordered validation/test split.")
        # Check reference identity; held-out reference scores are not used in gate fitting.
        reference = _reference_report(Path(reference_run_dir), reports, split_hash, archive_hash)

        val_predictions = []
        val_seconds = {}
        for name, module, plan, run_dir, weights in experts:
            _deadline_guard(deadline)
            torch.cuda.synchronize(device)
            began = monotonic()
            if name == "terramind":
                encoder = terra._load_encoder(weights, torch, device, deadline)
            else:
                encoder = module._load_encoder(weights, device, deadline)
            head = _load_head(run_dir, reports[name], plan, torch, device, deadline)
            features = module._encode_fixed_split(encoder, x_val, torch, device, deadline)
            val_predictions.append(_head_log_probs(head, features, torch, device, deadline))
            torch.cuda.synchronize(device)
            val_seconds[name] = round(monotonic() - began, 3)
            del encoder, head, features
            torch.cuda.empty_cache()

        began = monotonic()
        gate, center, scale, best_epoch, history = _fit_gate(x_val, y_val, val_predictions, torch, deadline)
        router_train_seconds = monotonic() - began
        del val_predictions, x_val, y_val
        _deadline_guard(deadline)

        # Freeze the trained gate BEFORE looking at test outcomes.
        began = monotonic()
        with torch.no_grad():
            assignments = gate((_gate_features(x_test, torch) - center) / scale).argmax(dim=1)
        gate_seconds = monotonic() - began
        routed = torch.empty((len(y_test), len(data.LABELS)), dtype=torch.float32)
        completed = torch.zeros(len(y_test), dtype=torch.bool)
        counts, test_seconds = {}, {}
        # Truly conditional execution: skip the expert entirely for an empty
        # route, otherwise send ONLY its selected subset of fixed test samples.
        for expert_id, (name, module, plan, run_dir, weights) in enumerate(experts):
            _deadline_guard(deadline)
            indices = torch.nonzero(assignments == expert_id, as_tuple=True)[0]
            counts[name] = int(len(indices))
            if not len(indices):
                test_seconds[name] = 0.0
                continue
            torch.cuda.synchronize(device)
            began = monotonic()
            if name == "terramind":
                encoder = terra._load_encoder(weights, torch, device, deadline)
            else:
                encoder = module._load_encoder(weights, device, deadline)
            head = _load_head(run_dir, reports[name], plan, torch, device, deadline)
            features = module._encode_fixed_split(encoder, x_test[indices], torch, device, deadline)
            routed[indices] = _routed_subset_log_probs(head, features, torch, device, deadline)
            completed[indices] = True
            torch.cuda.synchronize(device)
            test_seconds[name] = round(monotonic() - began, 3)
            del encoder, head, features
            torch.cuda.empty_cache()
        if not completed.all() or sum(counts.values()) != len(y_test):
            raise RuntimeError("Some held-out samples were not routed exactly once.")
        _deadline_guard(deadline)
        metric = _test_metrics(routed, y_test, torch)
        ref_scores = _reference_scores(reference)
        differences = {
            name: {
                "accuracy_percentage_points": 100 * (metric["accuracy"] - item["accuracy"]),
                "macro_f1_percentage_points": 100 * (metric["macro_f1"] - item["macro_f1"]),
            }
            for name, item in ref_scores.items()
        }
        ref_timing = reference.get("timing_seconds", {}).get("expert_local_load_and_test_pass")
        if not isinstance(ref_timing, dict):
            raise ValueError("Missing dense reference pass timings.")
        dense_seconds = sum(_number(ref_timing.get(name), "reference pass seconds") for name in cfg.EXPERTS)
        sparse_seconds = sum(test_seconds.values()) + gate_seconds
        _deadline_guard(deadline)
        # Small local research artifact, not a general-purpose model or service.
        _write_json_atomic(output / "router_parameters.json", {
            "experiment_id": cfg.EXPERIMENT_ID,
            "experts": list(cfg.EXPERTS), "new_trainable_parameters": sum(p.numel() for p in gate.parameters()),
            "feature_center": center.tolist(), "feature_scale": scale.tolist(),
            "weight": gate.weight.detach().tolist(), "bias": gate.bias.detach().tolist(),
            "selected_epoch": best_epoch,
        })
        _write_json_atomic(output / "history.json", history)
        _write_json_atomic(output / "report.json", {
            "schema": "openaerialai/environment-router-report/1",
            "experiment_id": cfg.EXPERIMENT_ID, "gpu": gpu,
            "source": data.ARCHIVE_RECORD, "archive_md5": archive_hash,
            "labels": list(data.LABELS), "source_image_size": data.IMAGE_SIZE,
            "validation_split_sha256": val_hash, "test_split_sha256": split_hash,
            "head_sha256": {name: reports[name]["best_head_sha256"] for name in cfg.EXPERTS},
            "model_weight_sha256": {name: plan.MODEL_SHA256 for name, _, plan, _, _ in experts},
            "new_trainable_parameters": sum(p.numel() for p in gate.parameters()),
            "selected_epoch": best_epoch,
            "gate_training_examples": cfg.GATE_TRAIN_PER_CLASS * len(data.LABELS),
            "gate_development_examples": cfg.GATE_DEV_PER_CLASS * len(data.LABELS),
            "test": metric, "reference_test": ref_scores, "router_minus_reference": differences,
            "aggregate_test_expert_counts": counts,
            "sparse_test_expert_sample_calls": len(y_test),
            "dense_reference_expert_sample_calls": len(y_test) * len(cfg.EXPERTS),
            "timing_seconds": {
                "validation_expert_load_and_pass": val_seconds,
                "cpu_router_training": round(router_train_seconds, 3),
                "cpu_test_router": round(gate_seconds, 6),
                "sparse_test_expert_load_and_pass": test_seconds,
                "sparse_test_pass_total": round(sparse_seconds, 3),
                "prior_dense_test_expert_pass_total": round(dense_seconds, 3),
                "total_including_setup_and_checks": round(monotonic() - started, 3),
            },
            "reference_gpu": reference["gpu"],
            "same_reported_gpu": gpu == reference["gpu"],
            "limitations": [
                "System-level top-1 conditional mixture, not token-level MoE or a jointly pretrained model.",
                "Small internal test split, reused from the fixed comparisons; no geographic independence.",
                "Expert heads were selected using the full validation split; router development is not independently held out from expert selection.",
                "One expert-sample call versus three does not establish a 3x speed or price improvement; loading and selected experts differ.",
                "Pass timings are from separate runs; same GPU name does not ensure equal conditions or billed units.",
                "Routing may collapse to one expert; measure counts without forcing balance or claiming specialization.",
            ],
        })
    except BaseException:
        (output / "status.txt").write_text(
            "Interrupted or failed; do not retry without separate approval.\n", encoding="utf-8"
        )
        raise
    (output / "status.txt").write_text("Router pilot complete; review aggregate metrics and usage.\n", encoding="utf-8")
    return output
