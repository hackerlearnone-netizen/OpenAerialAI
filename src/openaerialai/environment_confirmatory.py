"""One separately approved, confirmatory coarse natural-cover evaluation.

Only the original fixed EuroSAT RGB source and the three already trained
fixed heads from one completed suite. No fit, calibration, new models,
arbitrary images, per-image results, geographic metadata or network access.
"""
from hashlib import sha256
from io import BytesIO
from math import comb
from pathlib import Path
from random import Random
from time import monotonic
from typing import Any
from uuid import uuid4
import re
import zipfile

from . import colab_suite_plan as suite_cfg
from . import environment_gpu_plan as data
from . import environment_transfer as dino
from . import environment_transfer_plan as dino_cfg
from . import environment_terramind as terra
from . import environment_terramind_plan as terra_cfg
from . import environment_mobilenet as mobile
from . import environment_mobilenet_plan as mobile_cfg
from .environment_artifacts import (
    _coarse_split_sha256, test_split_sha256, validation_split_sha256,
)
from .environment_comparison import _read
from .environment_ensemble import _completed_report, _load_head, _soft_vote, _test_metrics
from .environment_gpu import (
    _archive_identity, _candidate_label, _deadline_guard, _read_splits, _write_json_atomic,
)
from .environment_runtime import require_terra_runtime
from .environment_threeway import _triple_vote

APPROVAL = "APPROVE_ONE_FIXED_CONFIRMATORY_COVER_EVALUATION"
EXPERIMENT_ID = "eurosat-natural-cover-confirmatory-v1"
PER_CLASS = 300
SAMPLE_COUNT = PER_CLASS * len(data.LABELS)
SEED = 20261219
MAX_SECONDS = 480
OLD_TEST_SHA256 = "434d29765fcf7b43f3af270e50e8a8c2fe0cacb901818f2d05dc5da3dc1f3c35"
OLD_VALIDATION_SHA256 = "55fcb964b7dcfade7b27531f6b7c2329b9c73f438297f020775aa7108c919e20"


def proposal() -> dict:
    return {
        "experiment_id": EXPERIMENT_ID,
        "source": data.ARCHIVE_RECORD,
        "labels": list(data.LABELS), "coarse_input": [data.IMAGE_SIZE, data.IMAGE_SIZE],
        "holdout_per_class": PER_CLASS, "holdout_count": SAMPLE_COUNT, "seed": SEED,
        "excluded": "exact coarse RGB tensors of all original train/validation/test examples",
        "primary_contrast": "fixed equal triple versus DINOv2, paired accuracy",
        "secondary": "descriptive aggregate metrics for three individual experts and fixed dual/triple",
        "max_seconds": MAX_SECONDS, "new_training": False, "automatic_download": False,
        "geographic_independence": False,
        "limitations": [
            "Sample-level disjointness only; spatial correlation and near duplicates may remain.",
            "Primary contrast chosen after prior exploratory results; new holdout is not a global benchmark.",
            "Exact paired test assumes independent pairs, which geographic correlation can violate.",
        ],
    }


def _coarse_identity(tensor: Any) -> bytes:
    # No filename, coordinate, or per-case identity is emitted or retained on disk.
    return sha256(tensor.contiguous().numpy().tobytes(order="C")).digest()


def _fresh_holdout(archive: Path, original: dict, torch: Any, Image: Any,
                   deadline: float) -> tuple[Any, Any]:
    # Exclude all prior train, validation and test tensors, irrespective of label.
    # Exact coarse-content exclusion also excludes exact original byte duplicates
    # when decoded with the same reviewed environment.
    seen = {_coarse_identity(x) for images, _ in original.values() for x in images}
    groups = {label: [] for label in data.LABELS}
    pixels, labels = [], []
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            label = _candidate_label(member.filename)
            if label is not None and not member.is_dir():
                if not 0 < member.file_size <= 256 * 1024:
                    raise ValueError("Unexpected image size.")
                groups[label].append(member)
        for class_id, label in enumerate(data.LABELS):
            members = sorted(groups[label], key=lambda item: item.filename)
            Random(SEED + class_id).shuffle(members)
            accepted = 0
            for member in members:
                _deadline_guard(deadline)
                with Image.open(BytesIO(handle.read(member))) as im:
                    if im.format != "JPEG" or im.size != (64, 64):
                        raise ValueError("Unexpected source image.")
                    rgb = im.convert("RGB").resize((data.IMAGE_SIZE, data.IMAGE_SIZE), Image.Resampling.BILINEAR)
                    x = torch.tensor(list(rgb.getdata()), dtype=torch.uint8)
                    x = x.reshape(data.IMAGE_SIZE, data.IMAGE_SIZE, 3).permute(2, 0, 1)
                ident = _coarse_identity(x)
                if ident in seen:
                    continue
                seen.add(ident)
                pixels.append(x)
                labels.append(class_id)
                accepted += 1
                if accepted == PER_CLASS:
                    break
            if accepted != PER_CLASS:
                raise ValueError("Insufficient new coarse-distinct samples; stop.")
    return torch.stack(pixels), torch.tensor(labels, dtype=torch.long)


def _log_probs(head: Any, features: Any, torch: Any, device: Any, deadline: float) -> Any:
    parts = []
    with torch.no_grad():
        for start in range(0, SAMPLE_COUNT, data.BATCH_SIZE):
            _deadline_guard(deadline)
            logits = head(features[start:start + data.BATCH_SIZE].to(device))
            parts.append(torch.nn.functional.log_softmax(logits.float(), dim=1).cpu())
    result = torch.cat(parts)
    if tuple(result.shape) != (SAMPLE_COUNT, len(data.LABELS)) or not torch.isfinite(result).all():
        raise ValueError("Unexpected confirmatory probability tensor.")
    return result


def exact_paired_pvalue(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar/binomial p-value on discordant pairs."""
    if (type(a_only) is not int or type(b_only) is not int or min(a_only, b_only) < 0
            or a_only + b_only > SAMPLE_COUNT):
        raise ValueError("Invalid discordant sample counts.")
    n = a_only + b_only
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(a_only, b_only) + 1)) / (2 ** n))


def run_confirmatory(
    *, suite_dir: str | Path, archive_path: str | Path,
    dino_weight_folder: str | Path, terra_weight_folder: str | Path,
    mobile_weight_folder: str | Path, approval: str, approval_reference: str,
    reuse_approval: str, source_review: str, dino_review: str, terra_review: str,
    mobile_review: str, compute_units_checked: bool,
) -> Path:
    """One specific new holdout; never fit or select models using these results."""
    if approval != APPROVAL or reuse_approval != suite_cfg.REUSE_APPROVAL:
        raise PermissionError("Obtain separate approval of this fixed holdout and verified artifact reuse.")
    if (source_review != data.SOURCE_REVIEW or dino_review != dino_cfg.MODEL_REVIEW
            or terra_review != terra_cfg.MODEL_REVIEW or mobile_review != mobile_cfg.MODEL_REVIEW):
        raise PermissionError("Review source and model rights.")
    if (not isinstance(approval_reference, str) or not approval_reference.strip()
            or len(approval_reference) > 200 or compute_units_checked is not True):
        raise PermissionError("Provide actual approval reference and verified compute-unit review.")
    started = monotonic()
    deadline = started + MAX_SECONDS
    root = Path(suite_dir).resolve()
    manifest = _read(root / "manifest.json")
    if manifest.get("suite_id") != suite_cfg.SUITE_ID or manifest.get("state") != "complete":
        raise ValueError("Require one complete trusted suite.")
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
    experts = (
        ("dinov2", dino, dino_cfg, Path(dino_weight_folder).resolve()),
        ("terramind", terra, terra_cfg, Path(terra_weight_folder).resolve()),
        ("mobilenet", mobile, mobile_cfg, Path(mobile_weight_folder).resolve()),
    )
    reports, dirs = {}, {}
    for name, module, plan, weights in experts:
        stage = manifest["stages"][name]
        run_dir = (root / stage["directory"]).resolve()
        if stage.get("state") != "complete" or run_dir.parent != root:
            raise ValueError("Invalid same-suite expert directory.")
        dirs[name] = run_dir
        reports[name] = _completed_report(run_dir, plan, deadline)
        module._weight_identity(weights, deadline)
        if (reports[name]["test_split_sha256"] != OLD_TEST_SHA256
                or reports[name].get("validation_split_sha256") != OLD_VALIDATION_SHA256):
            raise ValueError("Expert split identity differs from the recorded exploratory run.")
    original = _read_splits(archive, torch, Image, deadline)
    if (test_split_sha256(*original["test"], torch) != OLD_TEST_SHA256
            or validation_split_sha256(*original["validation"], torch) != OLD_VALIDATION_SHA256):
        raise ValueError("Original exploratory split reconstruction differs; stop.")
    x, y = _fresh_holdout(archive, original, torch, Image, deadline)
    del original
    digest = _coarse_split_sha256(x, y, torch, PER_CLASS, b"openaerialai-confirmatory-holdout-v1\0")
    scores, timings = {}, {}
    for name, module, plan, weights in experts:
        _deadline_guard(deadline)
        torch.cuda.synchronize(device)
        began = monotonic()
        if name == "terramind":
            encoder = module._load_encoder(weights, torch, device, deadline)
        else:
            encoder = module._load_encoder(weights, device, deadline)
        head = _load_head(dirs[name], reports[name], plan, torch, device, deadline)
        features = module._encode_fixed_split(encoder, x, torch, device, deadline)
        scores[name] = _log_probs(head, features, torch, device, deadline)
        torch.cuda.synchronize(device)
        timings[name] = round(monotonic() - began, 3)
        del encoder, head, features
        torch.cuda.empty_cache()
    a, b, c = (scores[name] for name in ("dinov2", "terramind", "mobilenet"))
    scores["fixed_dual"] = _soft_vote(a, b, torch)
    scores["fixed_triple"] = _triple_vote(a, b, c, torch)
    triple_correct = scores["fixed_triple"].argmax(1) == y
    dino_correct = scores["dinov2"].argmax(1) == y
    triple_only = int((triple_correct & ~dino_correct).sum().item())
    dino_only = int((dino_correct & ~triple_correct).sum().item())
    metrics = {name: _test_metrics(item, y, torch) for name, item in scores.items()}
    comparison = {
        "triple_only_correct": triple_only, "dinov2_only_correct": dino_only,
        "both_correct": int((triple_correct & dino_correct).sum().item()),
        "both_wrong": int((~triple_correct & ~dino_correct).sum().item()),
        "accuracy_difference_percentage_points": 100 * (triple_only - dino_only) / SAMPLE_COUNT,
        "two_sided_exact_pvalue": exact_paired_pvalue(triple_only, dino_only),
        "interpretation": "Paired sample-level analysis only; spatial dependence is not accounted for.",
    }
    _deadline_guard(deadline)
    output = root / f"confirmatory-{uuid4()}"
    output.mkdir(exist_ok=False)
    _write_json_atomic(output / "report.json", {
        "schema": "openaerialai/environment-confirmatory-report/1", "proposal": proposal(),
        "approval_reference": approval_reference, "gpu": gpu,
        "runtime": {**runtime, "torch": str(torch.__version__), "transformers": version("transformers")},
        "holdout_sha256": digest,
        "original_test_sha256": OLD_TEST_SHA256, "original_validation_sha256": OLD_VALIDATION_SHA256,
        "head_sha256": {name: r["best_head_sha256"] for name, r in reports.items()},
        "metrics": metrics, "primary_paired_comparison": comparison,
        "expert_local_load_and_pass_seconds": timings,
        "elapsed_seconds": round(monotonic() - started, 3),
    })
    return output
