"""Preregistered fixed calibration/routing study, no I/O or ML imports."""
from . import environment_gpu_plan as data

APPROVAL = "APPROVE_ONE_FIXED_CALIBRATION_ROUTER_STUDY"
EXPERIMENT_ID = "eurosat-natural-cover-calibrated-router-v1"
MAX_SECONDS = 720
SEED = 20261220
EXPERTS = ("dinov2", "terramind", "mobilenet")
PAIRS = ((0, 1), (0, 2), (1, 2))
PER_CLASS = {"calibration": 100, "router_train": 150, "router_dev": 60, "test": 300}
TEMPERATURES = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
GATE_FEATURES = 6
GATE_EPOCHS = 40
GATE_LR = 0.03


def proposal() -> dict:
    return {
        "experiment_id": EXPERIMENT_ID, "source": data.ARCHIVE_RECORD,
        "archive_md5": data.ARCHIVE_MD5, "labels": list(data.LABELS),
        "image_size": [data.IMAGE_SIZE, data.IMAGE_SIZE], "seed": SEED,
        "counts": {k: n * len(data.LABELS) for k, n in PER_CLASS.items()},
        "exclude": "original splits and reserved v0.12 confirmatory holdout, exact coarse content",
        "temperatures": list(TEMPERATURES), "temperature_fit": "calibration NLL only",
        "router_supervision": "multi-label correctness of each expert or each fixed pair",
        "router_selection": "development routed accuracy, then development BCE, earliest tie",
        "gate_inputs": "existing six nonspatial channel means and standard deviations",
        "gate_epochs": GATE_EPOCHS, "gate_learning_rate": GATE_LR,
        "new_parameters_per_gate": (GATE_FEATURES + 1) * len(EXPERTS),
        "primary_contrast": "calibrated top-2 versus uncalibrated fixed triple on new test",
        "secondary": ["fixed calibrated triple", "calibrated top-1", "original top-1 replay", "individual experts"],
        "soft_seconds": MAX_SECONDS, "geographic_independence": False,
        "backbones_and_heads_frozen": True, "automatic_retry": False,
        "automatic_upload": False, "exports_per_image_or_gate_parameters": False,
    }
