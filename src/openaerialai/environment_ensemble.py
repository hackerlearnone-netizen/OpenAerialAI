"""Fixed environmental ensemble evaluation, not a general inference API.

Evaluate two previously approved, frozen environmental classifiers and their
preregistered equal-weight soft vote on the same fixed coarse test split.
No new model training, arbitrary imagery, routing, saved per-image predictions,
external downloads, model publication, or deployment.
"""
from math import log
from pathlib import Path
import re
from time import monotonic
from typing import Any
from uuid import uuid4

from .environment_runtime import require_terra_runtime
from . import environment_gpu_plan as data
from . import environment_transfer_plan as dino_cfg
from . import environment_terramind_plan as terra_cfg
from . import environment_ensemble_plan as cfg
from . import environment_transfer as dino
from . import environment_terramind as terra
from .environment_artifacts import head_sha256, test_split_sha256
from .environment_comparison import _read, _validate
from .environment_gpu import (
    _archive_identity, _deadline_guard, _metrics, _read_splits, _write_json_atomic,
)


def _completed_report(run_dir: Path, expert_cfg: Any, deadline: float) -> dict:
    status = run_dir / "status.txt"
    if (not status.is_file() or status.stat().st_size > 1024
            or status.read_text(encoding="utf-8").strip()
            != "Pilot complete; review metrics and compute usage."):
        raise ValueError("Use only a completed, trusted local 0.14.0 expert run.")
    report = _read(run_dir / "report.json")
    _validate(report, expert_cfg)
    for name in ("best_head_sha256", "test_split_sha256"):
        if not isinstance(report.get(name), str) or not re.fullmatch(r"[0-9a-f]{64}", report[name]):
            raise ValueError("Expected completed 0.14.0 report identity fields.")
    epoch = report.get("best_epoch")
    if type(epoch) is not int or not 1 <= epoch <= expert_cfg.HEAD_EPOCHS:
        raise ValueError("Invalid selected validation epoch.")
    if head_sha256(run_dir / "best_head.pt", deadline) != report["best_head_sha256"]:
        raise ValueError("Head checkpoint checksum does not match the completed report.")
    return report


def _load_head(run_dir: Path, report: dict, expert_cfg: Any, torch: Any,
               device: Any, deadline: float) -> Any:
    head_path = run_dir / "best_head.pt"
    _deadline_guard(deadline)
    # Check the identity again at time of load; hashes are not signatures.
    if head_sha256(head_path, deadline) != report["best_head_sha256"]:
        raise ValueError("Head identity changed; stop for review.")
    payload = torch.load(head_path, map_location="cpu", weights_only=True)
    expected = {
        "experiment_id": expert_cfg.EXPERIMENT_ID,
        "epoch": report["best_epoch"],
        "backbone": expert_cfg.MODEL_ID,
        "backbone_sha256": expert_cfg.MODEL_SHA256,
        "labels": list(data.LABELS),
        "source_image_size": data.IMAGE_SIZE,
    }
    if not isinstance(payload, dict) or any(payload.get(k) != v for k, v in expected.items()):
        raise ValueError("Head checkpoint metadata does not match the approved completed run.")
    state = payload.get("model_state")
    shapes = {"weight": (len(data.LABELS), expert_cfg.FEATURE_SIZE), "bias": (len(data.LABELS),)}
    if not isinstance(state, dict) or set(state) != set(shapes):
        raise ValueError("Unexpected head architecture.")
    for name, shape in shapes.items():
        tensor = state[name]
        if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                or tensor.dtype != torch.float32 or tensor.layout != torch.strided
                or not torch.isfinite(tensor).all()):
            raise ValueError("Unexpected or nonfinite head weights.")
    head = torch.nn.Linear(expert_cfg.FEATURE_SIZE, len(data.LABELS))
    head.load_state_dict(state, strict=True)
    head.requires_grad_(False)
    head.eval()
    return head.to(device)


def _head_log_probs(head: Any, features: Any, torch: Any, device: Any, deadline: float) -> Any:
    parts = []
    with torch.no_grad():
        for start in range(0, len(features), data.BATCH_SIZE):
            _deadline_guard(deadline)
            logits = head(features[start:start + data.BATCH_SIZE].to(device))
            parts.append(torch.nn.functional.log_softmax(logits.float(), dim=1).cpu())
    result = torch.cat(parts)
    if tuple(result.shape) != (len(data.LABELS) * data.TEST_PER_CLASS, len(data.LABELS)):
        raise ValueError("Unexpected fixed test probability shape.")
    if not torch.isfinite(result).all():
        raise RuntimeError("Nonfinite expert probabilities.")
    return result


def _soft_vote(a: Any, b: Any, torch: Any) -> Any:
    """Fixed 50/50 probability mixture, expressed stably in log space."""
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError("Expert outputs must align on the exact same ordered samples.")
    return torch.logaddexp(a, b) - log(2.0)


def _test_metrics(log_probs: Any, y: Any, torch: Any) -> dict:
    confusion = [[0] * len(data.LABELS) for _ in data.LABELS]
    predictions = log_probs.argmax(1)
    for target, predicted in zip(y.tolist(), predictions.tolist()):
        confusion[target][predicted] += 1
    loss = -log_probs[torch.arange(len(y)), y].sum().item()
    return _metrics(confusion, float(loss), len(y))


def run_environment_ensemble_evaluation(
    *, archive_path: str | Path, dino_weight_folder: str | Path,
    terra_weight_folder: str | Path, dino_run_dir: str | Path, terra_run_dir: str | Path,
    approval: str, source_review: str, dino_review: str, terra_review: str,
    artifact_review: str, approval_reference: str, compute_units_checked: bool,
    output_root: str | Path,
) -> Path:
    """One separately approved evaluation of the fixed environmental pilot only."""
    cfg.validate_approval(
        approval, source_review, dino_review, terra_review, artifact_review,
        approval_reference, compute_units_checked,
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
    terra_version, torchgeo_version = terra_runtime["terratorch"], terra_runtime["torchgeo"]
    transformers_version = version("transformers")
    if not torch.cuda.is_available():
        raise RuntimeError("Select one approved L4 or A100 runtime; no CPU fallback.")
    gpu = torch.cuda.get_device_name(0)
    if not any(re.search(r"\b" + name + r"\b", gpu.upper()) for name in data.SUPPORTED_GPU):
        raise RuntimeError(f"Unsupported GPU: {gpu}")
    device = torch.device("cuda:0")
    output = Path(output_root) / f"eurosat-soft-vote-{uuid4()}"
    output.mkdir(parents=True, exist_ok=False)
    _write_json_atomic(output / "proposal.json", {
        "proposal": cfg.proposal(), "approval_reference": approval_reference,
        "gpu": gpu, "torch_version": str(torch.__version__),
        "pillow_version": pillow_version, "terratorch_version": terra_version, "torchgeo_version": torchgeo_version,
        "transformers_version": transformers_version, "cuda_version": torch.version.cuda,
    })
    try:
        archive = Path(archive_path)
        archive_hash = _archive_identity(archive, deadline)
        dino_dir, terra_dir = Path(dino_run_dir), Path(terra_run_dir)
        dino_report = _completed_report(dino_dir, dino_cfg, deadline)
        terra_report = _completed_report(terra_dir, terra_cfg, deadline)
        if dino_report["test_split_sha256"] != terra_report["test_split_sha256"]:
            raise ValueError("The two completed runs used different ordered coarse test data.")
        dino_weights = Path(dino_weight_folder).resolve()
        terra_weights = Path(terra_weight_folder).resolve()
        dino._weight_identity(dino_weights, deadline)
        terra._weight_identity(terra_weights, deadline)
        splits = _read_splits(archive, torch, Image, deadline)
        x_test, y_test = splits["test"]
        del splits
        split_hash = test_split_sha256(x_test, y_test, torch)
        if split_hash != dino_report["test_split_sha256"]:
            raise ValueError("Recreated test split differs from completed runs; stop.")
        # Sequential execution reduces resident GPU model memory; only test
        # probabilities are retained in memory across the two passes.
        torch.cuda.synchronize(device)
        t0 = monotonic()
        encoder = dino._load_encoder(dino_weights, device, deadline)
        head = _load_head(dino_dir, dino_report, dino_cfg, torch, device, deadline)
        features = dino._encode_fixed_split(encoder, x_test, torch, device, deadline)
        a = _head_log_probs(head, features, torch, device, deadline)
        torch.cuda.synchronize(device)
        dino_seconds = monotonic() - t0
        del encoder, head, features
        torch.cuda.empty_cache()
        _deadline_guard(deadline)

        torch.cuda.synchronize(device)
        t1 = monotonic()
        encoder = terra._load_encoder(terra_weights, torch, device, deadline)
        head = _load_head(terra_dir, terra_report, terra_cfg, torch, device, deadline)
        features = terra._encode_fixed_split(encoder, x_test, torch, device, deadline)
        b = _head_log_probs(head, features, torch, device, deadline)
        torch.cuda.synchronize(device)
        terra_seconds = monotonic() - t1
        del encoder, head, features
        torch.cuda.empty_cache()
        _deadline_guard(deadline)

        t2 = monotonic()
        combined = _soft_vote(a, b, torch)
        fusion_seconds = monotonic() - t2
        scores_dino = _test_metrics(a, y_test, torch)
        scores_terra = _test_metrics(b, y_test, torch)
        scores_ensemble = _test_metrics(combined, y_test, torch)
        results = {"dinov2": scores_dino, "terramind": scores_terra, "ensemble": scores_ensemble}
        deltas = {
            expert: {
                "accuracy_percentage_points": 100 * (scores_ensemble["accuracy"] - results[expert]["accuracy"]),
                "macro_f1_percentage_points": 100 * (scores_ensemble["macro_f1"] - results[expert]["macro_f1"]),
            }
            for expert in ("dinov2", "terramind")
        }
        disagreement = int((a.argmax(1) != b.argmax(1)).sum().item())
        _deadline_guard(deadline)
        _write_json_atomic(output / "report.json", {
            "schema": "openaerialai/environment-ensemble-report/1",
            "experiment_id": cfg.EXPERIMENT_ID,
            "gpu": gpu, "source": data.ARCHIVE_RECORD, "archive_md5": archive_hash,
            "test_split_sha256": split_hash, "labels": list(data.LABELS),
            "source_image_size": data.IMAGE_SIZE,
            "head_sha256": {"dinov2": dino_report["best_head_sha256"],
                            "terramind": terra_report["best_head_sha256"]},
            "model_weight_sha256": {"dinov2": dino_cfg.MODEL_SHA256,
                                    "terramind": terra_cfg.MODEL_SHA256},
            "expert_vote_weights": list(cfg.MODEL_WEIGHTS), "new_trainable_parameters": 0,
            "test": results, "ensemble_minus_expert": deltas,
            "expert_disagreement_count": disagreement,
            "timing_seconds": {
                "dinov2_local_load_and_test_pass": round(dino_seconds, 3),
                "terramind_local_load_and_test_pass": round(terra_seconds, 3),
                "cpu_probability_fusion": round(fusion_seconds, 6),
                "total_including_setup_and_checks": round(monotonic() - started, 3),
            },
            "limitations": [
                "One fixed internal hold-out; no independent geographic validation.",
                "Equal weighting was fixed before any experiment; do not tune this hold-out.",
                "Both encoders are executed, so this is a dense ensemble, not a sparse MoE.",
                "Model-pass times include loading and transfer; they are not billed time or production latency.",
                "Actual Colab compute units must be checked separately by the owner.",
                "Local checkpoint hashes are identity checks, not proof of authenticity.",
            ],
        })
    except BaseException:
        (output / "status.txt").write_text(
            "Interrupted or failed; do not retry without separate approval.\n", encoding="utf-8"
        )
        raise
    (output / "status.txt").write_text("Evaluation complete; review aggregate metrics and usage.\n", encoding="utf-8")
    return output
