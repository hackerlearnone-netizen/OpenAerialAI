"""Fixed EuroSATSpatial natural-cover protocol; no I/O or ML imports."""
from . import environment_gpu_plan as data

EXPERIMENT_ID = "eurosat-natural-cover-spatial-v1"
APPROVAL = "APPROVE_ONE_FIXED_EUROSAT_SPATIAL_STUDY"
SPLIT_REVIEW = "TORCHGEO_EUROSAT_SPATIAL_TERMS_AND_SPLITS_REVIEWED"
SPLIT_REVISION = "1ce6f1bfb56db63fd91b6ecc466ea67f2509774c"
SPLIT_SOURCE = f"https://huggingface.co/datasets/torchgeo/eurosat/resolve/{SPLIT_REVISION}/"
# Exact published v0.8.1 TorchGeo manifest identities; no multispectral imagery.
SPLITS = {
    "train": ("eurosat-spatial-train.txt", "7be3254be39f23ce4d4d144290c93292", 16200),
    "val": ("eurosat-spatial-val.txt", "acf392290050bb3df790dc8fc0ebf193", 5400),
    "test": ("eurosat-spatial-test.txt", "5ec1733f9c16116bf0aa2d921fc613ef", 5400),
}
MAX_MANIFEST_BYTES = 512 * 1024
SEED = 20261221
PER_CLASS = {
    "train": data.TRAIN_PER_CLASS, "head_validation": data.VALIDATION_PER_CLASS,
    "calibration": 40, "router_train": 80, "router_dev": 30, "test": 180,
}
REGION_PARTITIONS = {
    "train": ("train",),
    "val": ("head_validation", "calibration", "router_train", "router_dev"),
    "test": ("test",),
}
MAX_SECONDS = 900


def proposal() -> dict:
    return {
        "experiment_id": EXPERIMENT_ID, "source": data.ARCHIVE_RECORD,
        "archive_md5": data.ARCHIVE_MD5,
        "split_definition": "TorchGeo EuroSATSpatial published longitude-based 60/20/20",
        "split_revision": SPLIT_REVISION, "split_manifest_md5": {k: v[1] for k, v in SPLITS.items()},
        "region_partitions": {k: list(v) for k, v in REGION_PARTITIONS.items()},
        "labels": list(data.LABELS), "source_image_size": data.IMAGE_SIZE, "seed": SEED,
        "selected_counts": {n: size * len(data.LABELS) for n, size in PER_CLASS.items()},
        "new_heads": True, "expert_backbones_frozen": True, "reuse_random_heads": False,
        "include_cnn_baseline": True, "calibration_and_router_fit_only_on_validation_region": True,
        "no_test_based_selection": True, "geographic_buffer_verified": False,
        "pretraining_geographic_independence_verified": False,
        "soft_seconds": MAX_SECONDS, "automatic_retry": False, "automatic_upload": False,
        "export_locations_or_per_image_results": False,
    }
