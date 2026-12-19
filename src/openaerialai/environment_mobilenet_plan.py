"""Unexecuted, fixed proposal for one coarse MobileNetV3 environmental comparison."""
from typing import Any
from . import environment_gpu_plan as baseline

EXPERIMENT_ID = "eurosat-natural-cover-mobilenetv3-small-linear-v1"
APPROVAL = "APPROVE_ONE_ENVIRONMENT_MOBILENET_PILOT"
MODEL_REVIEW = "MOBILENETV3_SMALL_TERMS_AND_WEIGHTS_REVIEWED"
MODEL_ID = "timm/mobilenetv3_small_100.lamb_in1k"
TIMM_MODEL = "mobilenetv3_small_100.lamb_in1k"
TIMM_VERSION = "1.0.15"
MODEL_URL = "https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k/blob/main/model.safetensors"
MODEL_SHA256 = "46d2c063b18125884c48937afa4c49e18128869e52e8db96df48bf0a4d7ff697"
MODEL_FILENAME = "model.safetensors"
MAX_WEIGHT_BYTES = 16 * 1024 * 1024
ENCODER_INPUT_SIZE = 112  # Upsampling only; source information remains 16 x 16.
FEATURE_SIZE = 1024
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
        "timm_version_required": TIMM_VERSION,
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
        raise PermissionError("Wait for specific owner approval of this MobileNet pilot.")
    if model_review != MODEL_REVIEW:
        raise PermissionError("Review the declared model terms, provenance and pinned weights.")
    baseline.validate_approval(
        baseline.APPROVAL, source_review, approval_reference, compute_units_checked
    )
