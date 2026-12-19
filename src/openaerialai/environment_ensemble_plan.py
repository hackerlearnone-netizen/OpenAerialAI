"""Fixed, evaluation-only soft-vote proposal; no I/O or ML imports."""
from typing import Any

from . import environment_gpu_plan as data
from . import environment_transfer_plan as dino
from . import environment_terramind_plan as terra

EXPERIMENT_ID = "eurosat-natural-cover-fixed-soft-vote-v1"
APPROVAL = "APPROVE_ONE_ENVIRONMENT_ENSEMBLE_EVALUATION"
ARTIFACT_REVIEW = "BOTH_COMPLETED_TRUSTED_LOCAL_RUNS_REVIEWED"
MAX_SECONDS = 300
MODEL_WEIGHTS = (0.5, 0.5)


def proposal() -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "provider": "Colab",
        "purpose": "Fixed soft voting for three broad natural land-cover classes",
        "source": data.ARCHIVE_RECORD,
        "archive_md5": data.ARCHIVE_MD5,
        "labels": list(data.LABELS),
        "source_image_size": [data.IMAGE_SIZE, data.IMAGE_SIZE],
        "test_examples": len(data.LABELS) * data.TEST_PER_CLASS,
        "experts": [dino.MODEL_ID, terra.MODEL_ID],
        "expert_weight_sha256": [dino.MODEL_SHA256, terra.MODEL_SHA256],
        "combination": "Unchanged equal-weight mean of class probabilities",
        "expert_vote_weights": list(MODEL_WEIGHTS),
        "training": False,
        "new_trainable_parameters": 0,
        "supported_gpu": list(data.SUPPORTED_GPU),
        "soft_wall_time_limit_seconds": MAX_SECONDS,
        "requires_two_completed_local_runs": True,
        "requires_matching_test_split_and_head_checksums": True,
        "requires_owner_approval": True,
        "requires_source_and_both_model_reviews": True,
        "requires_compute_unit_check": True,
        "automatic_download": False,
        "automatic_upload": False,
        "automatic_retry": False,
        "export_per_image_predictions_or_embeddings": False,
    }


def validate_approval(
    approval: str, source_review: str, dino_review: str, terra_review: str,
    artifact_review: str, approval_reference: str, compute_units_checked: bool,
) -> None:
    if approval != APPROVAL:
        raise PermissionError("Obtain specific approval of this one evaluation.")
    if dino_review != dino.MODEL_REVIEW or terra_review != terra.MODEL_REVIEW:
        raise PermissionError("Review the exact two model sources and terms.")
    if artifact_review != ARTIFACT_REVIEW:
        raise PermissionError("Review the two completed, trusted, local run artifacts.")
    data.validate_approval(
        data.APPROVAL, source_review, approval_reference, compute_units_checked
    )
