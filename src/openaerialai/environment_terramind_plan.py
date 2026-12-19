"""Unexecuted, fixed proposal for one coarse TerraMind environmental comparison."""
from typing import Any
from . import environment_gpu_plan as baseline

EXPERIMENT_ID = "eurosat-natural-cover-terramind-tiny-linear-v1"
APPROVAL = "APPROVE_ONE_ENVIRONMENT_TERRAMIND_PILOT"
MODEL_REVIEW = "TERRAMIND_TINY_TERMS_AND_WEIGHTS_REVIEWED"
MODEL_ID = "ibm-esa-geospatial/TerraMind-1.0-tiny"
TERRATORCH_VERSION = "1.2.5"
TORCHGEO_VERSION = "0.8.1"
MODEL_URL = "https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny/blob/3e763e7a7daa25e73bbe01616bc1ba91ed02a217/TerraMind_v1_tiny.pt"
MODEL_SHA256 = "e56ea9ebcd4451078b9ca4893d5cd8a89bbee376ae16829c3e7fbbbc76de0eba"
MODEL_FILENAME = "TerraMind_v1_tiny.pt"
MAX_WEIGHT_BYTES = 250 * 1024 * 1024
ENCODER_INPUT_SIZE = 112  # Upsampling only; source information remains 16 x 16.
FEATURE_SIZE = 192
ENCODER_BATCH_SIZE = 16
HEAD_EPOCHS = 8
HEAD_LR = 0.003
MAX_SECONDS = 300


def proposal() -> dict[str, Any]:
    return {
        **baseline.proposal(),
        "experiment_id": EXPERIMENT_ID,
        "backbone": MODEL_ID,
        "backbone_license_declared": "Apache-2.0",
        "backbone_weights_url": MODEL_URL,
        "backbone_weights_sha256": MODEL_SHA256,
        "backbone_frozen": True,
        "input_modality": "RGB",
        "terratorch_version_required": TERRATORCH_VERSION,
        "torchgeo_version_required": TORCHGEO_VERSION,
        "encoder_input_size": [ENCODER_INPUT_SIZE, ENCODER_INPUT_SIZE],
        "encoder_batch_size": ENCODER_BATCH_SIZE,
        "feature_width": FEATURE_SIZE,
        "trainable_head_parameters": (FEATURE_SIZE + 1) * len(baseline.LABELS),
        "max_epochs": HEAD_EPOCHS,
        "head_learning_rate": HEAD_LR,
        "soft_wall_time_limit_seconds": MAX_SECONDS,
        "requires_model_review": True,
        "automatic_download": False,
        "automatic_upload": False,
        "automatic_retry": False,
        "export_backbone_or_embeddings": False,
    }


def validate_approval(
    approval: str, source_review: str, model_review: str,
    approval_reference: str, compute_units_checked: bool
) -> None:
    if approval != APPROVAL:
        raise PermissionError("Wait for specific owner approval of this TerraMind pilot.")
    if model_review != MODEL_REVIEW:
        raise PermissionError("Review the declared model terms, provenance and pinned weights.")
    baseline.validate_approval(
        baseline.APPROVAL, source_review, approval_reference, compute_units_checked
    )
