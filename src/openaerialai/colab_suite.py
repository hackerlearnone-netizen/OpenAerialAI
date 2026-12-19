"""Fail-closed, one-session sequence for the existing fixed environmental studies.

Only the seven known stages and exact reviewed source/models. No user-defined
jobs, downloads, installs, cloud submission, arbitrary imagery or automatic
retry/resume. All stages require separate advance approval and the owner must
explicitly authorize reuse of newly created, verified same-suite artifacts.
"""
from pathlib import Path
from time import monotonic
from uuid import uuid4
from typing import Any
import gc
import re

from .environment_runtime import require_terra_runtime
from . import colab_suite_plan as cfg
from . import first_experiment as synthetic_cfg
from . import environment_gpu_plan as cnn_cfg
from . import environment_transfer_plan as dino_cfg
from . import environment_terramind_plan as terra_cfg
from . import environment_mobilenet_plan as mobile_cfg
from . import environment_threeway_plan as five_cfg
from . import environment_router_plan as router_cfg
from . import environment_transfer as dino
from . import environment_terramind as terra
from . import environment_mobilenet as mobile
from . import environment_threeway as five
from . import environment_router as router
from .environment_gpu import _archive_identity, _deadline_guard, _write_json_atomic, run_environment_gpu_pilot
from .environment_comparison import _read, _number
from .environment_ensemble import _completed_report
from .local_runner import run_local_synthetic


def _ready_runtime_and_inputs(archive: Path, dino_weights: Path, terra_weights: Path,
                              mobile_weights: Path, deadline: float) -> tuple[Any, dict]:
    """After all approvals, verify prerequisites before commencing any stage."""
    # Fail on missing/bad local inputs before importing the ML runtime.
    _archive_identity(archive, deadline)
    dino._weight_identity(dino_weights, deadline)
    terra._weight_identity(terra_weights, deadline)
    mobile._weight_identity(mobile_weights, deadline)
    from importlib.metadata import version
    from packaging.version import Version
    import torch
    from PIL import __version__ as pillow_version
    from transformers import Dinov2Config, Dinov2Model  # API availability, no model loaded
    from safetensors.torch import load_file
    import torchvision  # Validate the inherited CUDA/PyTorch companion import.
    if Version(str(torch.__version__).split("+")[0]) < Version("2.6.0"):
        raise RuntimeError("Use a reviewed PyTorch 2.6+ runtime.")
    terra_runtime = require_terra_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("Choose one reviewed Colab L4 or A100 GPU runtime.")
    gpu = torch.cuda.get_device_name(0)
    if not any(re.search(r"\b" + name + r"\b", gpu.upper()) for name in cnn_cfg.SUPPORTED_GPU):
        raise RuntimeError(f"Unsupported GPU: {gpu}")
    # The individual stages still verify identities before their own load.
    # Nothing is fetched or installed.
    _deadline_guard(deadline)
    return torch, {
        "gpu": gpu, "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "pillow_version": pillow_version, "transformers_version": version("transformers"),
        "torchvision_version": str(torchvision.__version__),
        "terratorch_version": terra_runtime["terratorch"], "torchgeo_version": terra_runtime["torchgeo"],
        "timm_version": terra_runtime["timm"],
    }


def _metric_row(metrics: dict, *, expected_samples: int) -> dict:
    if not isinstance(metrics, dict) or metrics.get("sample_count") != expected_samples:
        raise ValueError("Unexpected completed metric sample count.")
    return {
        "sample_count": expected_samples,
        "accuracy": _number(metrics.get("accuracy"), "accuracy", maximum=1),
        "macro_f1": _number(metrics.get("macro_f1"), "macro F1", maximum=1),
        "cross_entropy": _number(metrics.get("cross_entropy"), "cross entropy"),
    }


def _summary(paths: dict[str, Path]) -> dict:
    reports = {name: _read(path / "report.json") for name, path in paths.items()}
    baseline, reference, routed = reports["cnn"], reports["fiveway"], reports["router"]
    if (baseline.get("experiment_id") != cnn_cfg.EXPERIMENT_ID
            or reference.get("experiment_id") != five_cfg.EXPERIMENT_ID
            or routed.get("experiment_id") != router_cfg.EXPERIMENT_ID
            or not isinstance(reference.get("test_split_sha256"), str)
            or baseline.get("test_split_sha256") != reference["test_split_sha256"]
            or routed.get("test_split_sha256") != reference["test_split_sha256"]):
        raise ValueError("Completed studies do not share the same exact coarse test split.")
    valid_hash = routed.get("validation_split_sha256")
    test_hash = reference["test_split_sha256"]
    if (not isinstance(valid_hash, str) or baseline.get("validation_split_sha256") != valid_hash
            or any(reports[name].get("validation_split_sha256") != valid_hash
                   or reports[name].get("test_split_sha256") != test_hash
                   for name in ("dinov2", "terramind", "mobilenet"))):
        raise ValueError("Completed studies do not share exact validation/test identities.")
    count = len(cnn_cfg.LABELS) * cnn_cfg.TEST_PER_CLASS
    rows = {"cnn_from_scratch": _metric_row(baseline["test"], expected_samples=count)}
    for name in ("dinov2", "terramind", "mobilenet", "fixed_dual", "fixed_triple"):
        rows[name] = _metric_row(reference["test"][name], expected_samples=count)
    rows["learned_top1"] = _metric_row(routed["test"], expected_samples=count)
    return {
        "suite_id": cfg.SUITE_ID,
        "environmental_test_split_sha256": test_hash,
        "environmental_comparison": rows,
        "synthetic_smoke_test_only": {
            "accuracy": _number(reports["synthetic"]["test"]["accuracy"], "synthetic accuracy", maximum=1),
            "macro_f1": _number(reports["synthetic"]["test"]["macro_f1"], "synthetic macro F1", maximum=1),
            "not_comparable_to_environmental_rows": True,
        },
        "router_aggregate_expert_counts": routed["aggregate_test_expert_counts"],
        "dense_and_sparse_expert_sample_calls": {
            "dense": routed["dense_reference_expert_sample_calls"],
            "sparse": routed["sparse_test_expert_sample_calls"],
        },
        "router_timing_seconds": routed["timing_seconds"],
        "limitations": [
            "Single reused coarse internal hold-out, not independent geography or real-world superiority.",
            "Do not select or tune final models repeatedly based on these test results.",
            "The CPU smoke test is synthetic and not comparable to real-image rows.",
            "Actual Colab units are manually checked separately; reported application time is not billing.",
        ],
    }


def run_colab_suite(
    *, archive_path: str | Path, dino_weight_folder: str | Path,
    terra_weight_folder: str | Path, mobile_weight_folder: str | Path,
    output_root: str | Path, approval: str, reuse_approval: str,
    stage_approvals: dict[str, str], stage_references: dict[str, str],
    source_review: str, dino_review: str, terra_review: str, mobile_review: str,
    compute_units_checked: bool, available_compute_units: float,
    approved_estimate_units: float,
) -> Path:
    """One suite, one explicit set of approvals. Stop at the first failure."""
    cfg.validate_approval(
        approval=approval, reuse_approval=reuse_approval, stage_approvals=stage_approvals,
        stage_references=stage_references, source_review=source_review, dino_review=dino_review,
        terra_review=terra_review, mobile_review=mobile_review, compute_units_checked=compute_units_checked,
        available_compute_units=available_compute_units, approved_estimate_units=approved_estimate_units,
    )
    # Freeze caller-owned settings before any stages begin.
    stage_approvals, stage_references = dict(stage_approvals), dict(stage_references)
    started = monotonic()
    deadline = started + cfg.MAX_SECONDS
    suite_dir = Path(output_root).resolve() / f"colab-environment-suite-{uuid4()}"
    suite_dir.mkdir(parents=True, exist_ok=False)
    print("Suite directory:", suite_dir)
    manifest = {
        "suite_id": cfg.SUITE_ID, "proposal": cfg.proposal(), "state": "preflight",
        "owner_reported_available_units": available_compute_units,
        "owner_approved_estimated_units": approved_estimate_units,
        "stages": {name: {"state": "pending"} for name, _, _ in cfg.STAGES},
    }
    _write_json_atomic(suite_dir / "manifest.json", manifest)
    paths: dict[str, Path] = {}
    current_stage = None
    try:
        archive = Path(archive_path).resolve()
        dino_weights, terra_weights, mobile_weights = map(
            lambda item: Path(item).resolve(),
            (dino_weight_folder, terra_weight_folder, mobile_weight_folder),
        )
        torch, runtime = _ready_runtime_and_inputs(
            archive, dino_weights, terra_weights, mobile_weights,
            min(deadline, monotonic() + cfg.PREFLIGHT_SECONDS),
        )
        manifest["runtime"] = runtime
        manifest["state"] = "running"
        _write_json_atomic(suite_dir / "manifest.json", manifest)

        def base_args(name: str) -> dict:
            return {
                "archive_path": archive, "approval": stage_approvals[name],
                "source_review": source_review, "approval_reference": stage_references[name],
                "compute_units_checked": compute_units_checked, "output_root": suite_dir,
            }

        def expert_args(name: str) -> dict:
            # Use only newly returned directories within this exact suite,
            # never arbitrary external completed-run locations.
            return {
                **base_args(name),
                "dino_weight_folder": dino_weights, "terra_weight_folder": terra_weights,
                "mobile_weight_folder": mobile_weights,
                "dino_run_dir": paths["dinov2"], "terra_run_dir": paths["terramind"],
                "mobile_run_dir": paths["mobilenet"],
                "dino_review": dino_review, "terra_review": terra_review, "mobile_review": mobile_review,
            }

        # Explicit closed sequence, no dynamic dispatch on user input.
        for name, _, stage_limit in cfg.STAGES:
            if deadline - monotonic() < stage_limit:
                manifest["blocked_stage"] = name
                raise TimeoutError("Not enough remaining suite allowance for the next full stage.")
            current_stage = name
            state = manifest["stages"][name]
            state["state"] = "running"
            _write_json_atomic(suite_dir / "manifest.json", manifest)
            print(f"Starting approved stage: {name}")
            began = monotonic()
            if name == "synthetic":
                path = run_local_synthetic(
                    provider="colab", approval=stage_approvals[name],
                    approval_reference=stage_references[name], output_root=suite_dir,
                )
            elif name == "cnn":
                path = run_environment_gpu_pilot(**base_args(name))
            elif name == "dinov2":
                path = dino.run_environment_transfer_pilot(
                    **base_args(name), weight_folder=dino_weights, model_review=dino_review,
                )
            elif name == "terramind":
                path = terra.run_environment_terramind_pilot(
                    **base_args(name), weight_folder=terra_weights, model_review=terra_review,
                )
            elif name == "mobilenet":
                path = mobile.run_environment_mobilenet_pilot(
                    **base_args(name), weight_folder=mobile_weights, model_review=mobile_review,
                )
            elif name == "fiveway":
                # Owner explicitly approved reuse of these verified internal
                # artifacts; downstream evaluator rechecks hashes and metadata.
                path = five.run_environment_threeway_evaluation(
                    **expert_args(name), artifact_review=five_cfg.ARTIFACT_REVIEW,
                )
            elif name == "router":
                path = router.run_environment_router_pilot(
                    **expert_args(name), reference_run_dir=paths["fiveway"],
                    artifact_review=router_cfg.ARTIFACT_REVIEW,
                )
            else:
                raise RuntimeError("Unexpected fixed stage.")
            path = Path(path).resolve()
            if path.parent != suite_dir or not (path / "report.json").is_file():
                raise ValueError("Stage did not return a completed local suite artifact.")
            state["directory"] = path.name
            report = _read(path / "report.json")
            if name == "synthetic" and (report.get("experiment_id") != synthetic_cfg.EXPERIMENT_ID
                    or report.get("status") != "complete" or report.get("completed_epochs") != synthetic_cfg.MAX_EPOCHS):
                raise RuntimeError("Synthetic infrastructure smoke test did not complete fully.")
            expert_plans = {"dinov2": dino_cfg, "terramind": terra_cfg, "mobilenet": mobile_cfg}
            if name in expert_plans:
                _completed_report(path, expert_plans[name], deadline)
                if not isinstance(report.get("validation_split_sha256"), str):
                    raise ValueError("Missing exact validation identity.")
            paths[name] = path
            # No retained models across stages. Free unused allocator cache.
            gc.collect()
            torch.cuda.synchronize(0)
            torch.cuda.empty_cache()
            _deadline_guard(deadline)
            state["state"] = "complete"
            state["elapsed_seconds"] = round(monotonic() - began, 3)
            _write_json_atomic(suite_dir / "manifest.json", manifest)
            current_stage = None

        summary = _summary(paths)
        _deadline_guard(deadline)
        _write_json_atomic(suite_dir / "summary.json", summary)
        manifest["state"] = "complete"
        manifest["elapsed_seconds"] = round(monotonic() - started, 3)
        _write_json_atomic(suite_dir / "manifest.json", manifest)
    except BaseException as exc:
        if current_stage is not None:
            manifest["stages"][current_stage]["state"] = "failed_or_interrupted"
        manifest["state"] = "stopped_no_retry"
        manifest["error_type"] = type(exc).__name__
        _write_json_atomic(suite_dir / "manifest.json", manifest)
        raise
    return suite_dir
