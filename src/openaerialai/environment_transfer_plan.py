"""Unexecuted, fixed proposal for one coarse environmental transfer pilot."""
from typing import Any
from . import environment_gpu_plan as baseline

EXPERIMENT_ID = "eurosat-natural-cover-dinov2-linear-v1"
APPROVAL = "APPROVE_ONE_ENVIRONMENT_TRANSFER_PILOT"
MODEL_REVIEW = "DINOV2_SMALL_TERMS_AND_WEIGHTS_REVIEWED"
MODEL_ID = "facebook/dinov2-small"
MODEL_URL = "https://huggingface.co/facebook/dinov2-small/blob/main/model.safetensors"
MODEL_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
MODEL_FILENAME = "model.safetensors"
MAX_WEIGHT_BYTES = 100 * 1024 * 1024
ENCODER_INPUT_SIZE = 112  # Upsampling only; source information remains 16 x 16.
FEATURE_SIZE = 384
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
        raise PermissionError("Wait for specific owner approval of this transfer pilot.")
    if model_review != MODEL_REVIEW:
        raise PermissionError("Review the declared model terms, provenance and pinned weights.")
    baseline.validate_approval(
        baseline.APPROVAL, source_review, approval_reference, compute_units_checked
    )
