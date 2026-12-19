"""Written, unexecuted regression checks for the spatial plan and manifests."""
import pytest
from openaerialai import environment_spatial_plan as cfg
from openaerialai.environment_spatial_data import _parse_names
from openaerialai.environment_spatial import run_spatial_study


def test_partition_counts_and_regions():
    p = cfg.proposal()
    assert p["selected_counts"] == {
        "train": 900, "head_validation": 180, "calibration": 120,
        "router_train": 240, "router_dev": 90, "test": 540,
    }
    assert cfg.REGION_PARTITIONS["test"] == ("test",)
    assert p["reuse_random_heads"] is False
    assert sum(v[2] for v in cfg.SPLITS.values()) == 27000


def test_canonical_published_names():
    assert _parse_names(b"Forest_1.jpg\nSeaLake_2.tif\n") == {"Forest_1.jpg", "SeaLake_2.jpg"}


@pytest.mark.parametrize("raw", [
    b"Forest_1.jpg\nForest_1.tif\n", b"../Forest_1.jpg\n",
    b"Unknown_1.jpg\n", b"Forest_1.png\n",
])
def test_reject_bad_manifest_entries(raw):
    with pytest.raises(ValueError):
        _parse_names(raw)


def test_approval_before_any_input_access():
    with pytest.raises(PermissionError):
        run_spatial_study(
            archive_path="missing", split_folder="missing",
            dino_weight_folder="missing", terra_weight_folder="missing",
            mobile_weight_folder="missing", output_root="missing",
            approval="", approval_reference="", split_review="", source_review="",
            dino_review="", terra_review="", mobile_review="", compute_units_checked=False,
        )
