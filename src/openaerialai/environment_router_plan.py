"""Fixed conditional expert research plan; no I/O or ML imports."""
from typing import Any

from . import environment_gpu_plan as data
from . import environment_transfer_plan as dino
from . import environment_terramind_plan as terra
from . import environment_mobilenet_plan as mobile

EXPERIMENT_ID = "eurosat-natural-cover-aggregate-router-top1-v1"
APPROVAL = "APPROVE_ONE_ENVIRONMENT_LEARNED_ROUTER_PILOT"
ARTIFACT_REVIEW = "THREE_EXPERT_RUNS_AND_DENSE_REFERENCE_REVIEWED"
EXPERTS = ("dinov2", "terramind", "mobilenet")
GATE_FEATURES = 6
GATE_TRAIN_PER_CLASS = 40
GATE_DEV_PER_CLASS = 20
GATE_EPOCHS = 20
GATE_LR = 0.03
MAX_SECONDS = 420


def proposal() -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "provider": "Colab",
        "purpose": "Learn sparse top-1 routing for the fixed natural-cover experiment",
        "source": data.ARCHIVE_RECORD,
        "archive_md5": data.ARCHIVE_MD5,
        "labels": list(data.LABELS),
        "source_image_size": [data.IMAGE_SIZE, data.IMAGE_SIZE],
        "experts": [dino.MODEL_ID, terra.MODEL_ID, mobile.MODEL_ID],
        "gate_input": "Six nonspatial RGB channel means and standard deviations",
        "gate_training_examples": GATE_TRAIN_PER_CLASS * len(data.LABELS),
        "gate_development_examples": GATE_DEV_PER_CLASS * len(data.LABELS),
        "test_examples": data.TEST_PER_CLASS * len(data.LABELS),
        "gate_epochs": GATE_EPOCHS,
        "gate_learning_rate": GATE_LR,
        "new_trainable_parameters": (GATE_FEATURES + 1) * len(EXPERTS),
        "expert_parameters_frozen": True,
        "test_experts_per_sample": 1,
        "reference_experts_per_sample": 3,
        "supported_gpu": list(data.SUPPORTED_GPU),
        "soft_wall_time_limit_seconds": MAX_SECONDS,
        "requires_three_completed_local_expert_runs": True,
        "requires_completed_five_way_reference": True,
        "requires_matching_validation_and_test_split_head_checksums": True,
        "requires_owner_approval": True,
        "automatic_download": False,
        "automatic_upload": False,
        "automatic_retry": False,
        "export_per_image_predictions_embeddings_or_routes": False,
    }


def validate_approval(
    approval: str, source_review: str, dino_review: str, terra_review: str,
    mobile_review: str, artifact_review: str, approval_reference: str,
    compute_units_checked: bool,
) -> None:
    if approval != APPROVAL:
        raise PermissionError("Obtain specific approval of this one learned-router pilot.")
    if (dino_review != dino.MODEL_REVIEW or terra_review != terra.MODEL_REVIEW
            or mobile_review != mobile.MODEL_REVIEW):
        raise PermissionError("Review the three exact model sources and terms.")
    if artifact_review != ARTIFACT_REVIEW:
        raise PermissionError("Review all completed local expert and reference artifacts.")
    data.validate_approval(data.APPROVAL, source_review, approval_reference, compute_units_checked)
