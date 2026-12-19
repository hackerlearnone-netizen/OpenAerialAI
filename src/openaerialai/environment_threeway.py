"""Fixed three-expert research comparison on the existing coarse natural-cover pilot.

Exactly three pinned models and the original fixed archive are supported.
No training, generalized router, user-supplied image inference, per-case
output, arbitrary model selection, or automated network/deployment actions.
"""
from math import log
from pathlib import Path
import re
from time import monotonic
from typing import Any
from uuid import uuid4

from .environment_runtime import require_terra_runtime
from . import environment_gpu_plan as data
from . import environment_threeway_plan as cfg
from . import environment_transfer_plan as dino_cfg
from . import environment_terramind_plan as terra_cfg
from . import environment_mobilenet_plan as mobile_cfg
from . import environment_transfer as dino
from . import environment_terramind as terra
from . import environment_mobilenet as mobile
from .environment_artifacts import test_split_sha256
from .environment_ensemble import (
    _completed_report, _load_head, _head_log_probs, _test_metrics, _soft_vote,
)
from .environment_gpu import (
    _archive_identity, _deadline_guard, _read_splits, _write_json_atomic,
)


def _triple_vote(a: Any, b: Any, c: Any, torch: Any) -> Any:
    """Preregistered one-third mean; no fit or test-based weight selection."""
    if tuple(a.shape) != tuple(b.shape) or tuple(a.shape) != tuple(c.shape):
        raise ValueError("Expert outputs must correspond to the same ordered test samples.")
    return torch.logaddexp(torch.logaddexp(a, b), c) - log(3.0)


def run_environment_threeway_evaluation(
    *, archive_path: str | Path, dino_weight_folder: str | Path,
    terra_weight_folder: str | Path, mobile_weight_folder: str | Path,
    dino_run_dir: str | Path, terra_run_dir: str | Path, mobile_run_dir: str | Path,
    approval: str, source_review: str, dino_review: str, terra_review: str,
    mobile_review: str, artifact_review: str, approval_reference: str,
    compute_units_checked: bool, output_root: str | Path,
) -> Path:
    """One separately approved evaluation on the same restricted test split."""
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
        raise RuntimeError("Require reviewed PyTorch 2.6+ for weights-only local loading.")
    terra_runtime = require_terra_runtime()
    terra_version, torchgeo_version, timm_version = (
        terra_runtime["terratorch"], terra_runtime["torchgeo"], terra_runtime["timm"],
    )
    transformers_version = version("transformers")
    if not torch.cuda.is_available():
        raise RuntimeError("Select one approved L4 or A100 runtime; no CPU fallback.")
    gpu = torch.cuda.get_device_name(0)
    if not any(re.search(r"\b" + name + r"\b", gpu.upper()) for name in data.SUPPORTED_GPU):
        raise RuntimeError(f"Unsupported GPU: {gpu}")
    device = torch.device("cuda:0")
    output = Path(output_root) / f"eurosat-threeway-{uuid4()}"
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
        # Closed list of fixed experts; no arbitrary architectures or images.
        experts = (
            ("dinov2", dino, dino_cfg, Path(dino_run_dir), Path(dino_weight_folder).resolve()),
            ("terramind", terra, terra_cfg, Path(terra_run_dir), Path(terra_weight_folder).resolve()),
            ("mobilenet", mobile, mobile_cfg, Path(mobile_run_dir), Path(mobile_weight_folder).resolve()),
        )
        reports = {}
        for name, module, plan, run_dir, weights in experts:
            reports[name] = _completed_report(run_dir, plan, deadline)
            module._weight_identity(weights, deadline)
        if len({r["test_split_sha256"] for r in reports.values()}) != 1:
            raise ValueError("The three completed runs used different ordered coarse test data.")
        splits = _read_splits(archive, torch, Image, deadline)
        x_test, y_test = splits["test"]
        del splits
        split_hash = test_split_sha256(x_test, y_test, torch)
        if split_hash != reports["dinov2"]["test_split_sha256"]:
            raise ValueError("Recreated test split differs from completed runs; stop.")

        probabilities, model_seconds = {}, {}
        # Execute one encoder at a time; keep only small class log-probability
        # tensors in memory for this fixed report, never written to storage.
        for name, module, plan, run_dir, weights in experts:
            _deadline_guard(deadline)
            torch.cuda.synchronize(device)
            began = monotonic()
            if name == "terramind":
                encoder = terra._load_encoder(weights, torch, device, deadline)
            else:
                encoder = module._load_encoder(weights, device, deadline)
            head = _load_head(run_dir, reports[name], plan, torch, device, deadline)
            features = module._encode_fixed_split(encoder, x_test, torch, device, deadline)
            probabilities[name] = _head_log_probs(head, features, torch, device, deadline)
            torch.cuda.synchronize(device)
            model_seconds[name] = round(monotonic() - began, 3)
            del encoder, head, features
            torch.cuda.empty_cache()
        _deadline_guard(deadline)
        a, b, c = (probabilities[name] for name in ("dinov2", "terramind", "mobilenet"))
        began = monotonic()
        probabilities["fixed_dual"] = _soft_vote(a, b, torch)
        probabilities["fixed_triple"] = _triple_vote(a, b, c, torch)
        fusion_seconds = monotonic() - began
        scores = {name: _test_metrics(values, y_test, torch) for name, values in probabilities.items()}
        triple = scores["fixed_triple"]
        deltas = {
            name: {
                "accuracy_percentage_points": 100 * (triple["accuracy"] - item["accuracy"]),
                "macro_f1_percentage_points": 100 * (triple["macro_f1"] - item["macro_f1"]),
            }
            for name, item in scores.items() if name != "fixed_triple"
        }
        _deadline_guard(deadline)
        _write_json_atomic(output / "report.json", {
            "schema": "openaerialai/environment-threeway-report/1",
            "experiment_id": cfg.EXPERIMENT_ID,
            "gpu": gpu, "source": data.ARCHIVE_RECORD, "archive_md5": archive_hash,
            "test_split_sha256": split_hash, "labels": list(data.LABELS),
            "source_image_size": data.IMAGE_SIZE,
            "head_sha256": {name: item["best_head_sha256"] for name, item in reports.items()},
            "model_weight_sha256": {name: plan.MODEL_SHA256 for name, _, plan, _, _ in experts},
            "fixed_dual_weights": [0.5, 0.5],
            "fixed_triple_weights": [1/3, 1/3, 1/3],
            "new_trainable_parameters": 0,
            "test": scores, "triple_minus_other": deltas,
            "timing_seconds": {
                "expert_local_load_and_test_pass": model_seconds,
                "cpu_fusion_both": round(fusion_seconds, 6),
                "total_including_setup_and_checks": round(monotonic() - started, 3),
            },
            "limitations": [
                "Same single internal coarse test set; no independent geographic benchmark.",
                "Both mixtures fixed before any run; do not tune on test outcomes.",
                "All selected experts execute; no sparse MoE or trained router.",
                "Pass times include local model load and transfer, not production latency or billing.",
                "Owner must record actual Colab units separately.",
            ],
        })
    except BaseException:
        (output / "status.txt").write_text(
            "Interrupted or failed; do not retry without separate approval.\n", encoding="utf-8"
        )
        raise
    (output / "status.txt").write_text("Evaluation complete; review aggregate metrics and usage.\n", encoding="utf-8")
    return output
