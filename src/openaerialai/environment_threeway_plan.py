"""Fixed three-expert coarse environmental evaluation proposal; no runtime I/O."""
from typing import Any

from . import environment_gpu_plan as data
from . import environment_transfer_plan as dino
from . import environment_terramind_plan as terra
from . import environment_mobilenet_plan as mobile

EXPERIMENT_ID = "eurosat-natural-cover-three-expert-fixed-v1"
APPROVAL = "APPROVE_ONE_ENVIRONMENT_THREE_EXPERT_EVALUATION"
ARTIFACT_REVIEW = "THREE_COMPLETED_TRUSTED_LOCAL_RUNS_REVIEWED"
MAX_SECONDS = 360


def proposal() -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "provider": "Colab",
        "purpose": "Fixed comparison of broad natural-cover classifiers",
        "source": data.ARCHIVE_RECORD,
        "archive_md5": data.ARCHIVE_MD5,
        "labels": list(data.LABELS),
        "source_image_size": [data.IMAGE_SIZE, data.IMAGE_SIZE],
        "test_examples": len(data.LABELS) * data.TEST_PER_CLASS,
        "experts": [dino.MODEL_ID, terra.MODEL_ID, mobile.MODEL_ID],
        "expert_weight_sha256": [dino.MODEL_SHA256, terra.MODEL_SHA256, mobile.MODEL_SHA256],
        "comparison": ["dinov2", "terramind", "mobilenet", "fixed_dual", "fixed_triple"],
        "fixed_dual_weights": [0.5, 0.5],
        "fixed_triple_weights": [1 / 3, 1 / 3, 1 / 3],
        "training": False,
        "new_trainable_parameters": 0,
        "supported_gpu": list(data.SUPPORTED_GPU),
        "soft_wall_time_limit_seconds": MAX_SECONDS,
        "requires_three_completed_local_runs": True,
        "requires_matching_test_split_and_head_checksums": True,
        "requires_owner_approval": True,
        "requires_source_and_all_model_reviews": True,
        "requires_compute_unit_check": True,
        "automatic_download": False,
        "automatic_upload": False,
        "automatic_retry": False,
        "export_per_image_predictions_or_embeddings": False,
    }


def validate_approval(
    approval: str, source_review: str, dino_review: str, terra_review: str,
    mobile_review: str, artifact_review: str, approval_reference: str,
    compute_units_checked: bool,
) -> None:
    if approval != APPROVAL:
        raise PermissionError("Obtain specific owner approval of this exact evaluation.")
    if (dino_review != dino.MODEL_REVIEW or terra_review != terra.MODEL_REVIEW
            or mobile_review != mobile.MODEL_REVIEW):
        raise PermissionError("Review the three exact model sources and applicable terms.")
    if artifact_review != ARTIFACT_REVIEW:
        raise PermissionError("Review the three completed, trusted local run artifacts.")
    data.validate_approval(data.APPROVAL, source_review, approval_reference, compute_units_checked)
