"""Fixed proposal for an environmental real-imagery pilot; no I/O or GPU calls."""
from typing import Any

EXPERIMENT_ID = "eurosat-natural-cover-pilot-v1"
APPROVAL = "APPROVE_ONE_ENVIRONMENT_GPU_PILOT"
SOURCE_REVIEW = "EUROSAT_V2_TERMS_REVIEWED"
ARCHIVE_RECORD = "https://zenodo.org/records/7711810"
ARCHIVE_NAME = "EuroSAT_RGB.zip"
ARCHIVE_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"
MAX_ARCHIVE_BYTES = 150 * 1024 * 1024
LABELS = ("Forest", "HerbaceousVegetation", "SeaLake")
IMAGE_SIZE = 16  # intentionally coarse environmental representations
TRAIN_PER_CLASS = 300
VALIDATION_PER_CLASS = 60
TEST_PER_CLASS = 60
MAX_EPOCHS = 4
BATCH_SIZE = 64
SEED = 204
MAX_SECONDS = 240
SUPPORTED_GPU = ("L4", "A100")


def proposal() -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "provider": "Colab",
        "purpose": "Coarse natural land-cover classification",
        "source": ARCHIVE_RECORD,
        "archive": ARCHIVE_NAME,
        "published_md5": ARCHIVE_MD5,
        "labels": list(LABELS),
        "training_examples": TRAIN_PER_CLASS * len(LABELS),
        "validation_examples": VALIDATION_PER_CLASS * len(LABELS),
        "test_examples": TEST_PER_CLASS * len(LABELS),
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "supported_gpu": list(SUPPORTED_GPU),
        "max_epochs": MAX_EPOCHS,
        "batch_size": BATCH_SIZE,
        "soft_wall_time_limit_seconds": MAX_SECONDS,
        "requires_owner_approval": True,
        "requires_source_review": True,
        "requires_compute_unit_check": True,
        "automatic_download": False,
        "automatic_upload": False,
        "automatic_retry": False,
        "cost": "Colab compute-unit consumption must be checked in the user's runtime.",
    }


def validate_approval(
    approval: str, source_review: str, approval_reference: str, compute_units_checked: bool
) -> None:
    if approval != APPROVAL:
        raise PermissionError("Wait for specific owner approval of this one GPU experiment.")
    if source_review != SOURCE_REVIEW:
        raise PermissionError("Review the exact source and Copernicus terms before proceeding.")
    if not isinstance(approval_reference, str) or not approval_reference.strip() or len(approval_reference) > 200:
        raise ValueError("A brief, non-sensitive approval reference is required.")
    if compute_units_checked is not True:
        raise ValueError("Confirm the selected Colab GPU and available compute units.")
