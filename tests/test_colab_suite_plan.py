"""Written but unexecuted tests for static suite approvals and sequencing."""
import pytest

from openaerialai import colab_suite_plan as cfg
from openaerialai import environment_gpu_plan as cnn
from openaerialai import environment_transfer_plan as dino
from openaerialai import environment_terramind_plan as terra
from openaerialai import environment_mobilenet_plan as mobile


def _approved():
    return dict(
        approval=cfg.APPROVAL,
        reuse_approval=cfg.REUSE_APPROVAL,
        stage_approvals={name: phrase for name, phrase, _ in cfg.STAGES},
        stage_references={name: "fictional test reference" for name, _, _ in cfg.STAGES},
        source_review=cnn.SOURCE_REVIEW,
        dino_review=dino.MODEL_REVIEW,
        terra_review=terra.MODEL_REVIEW,
        mobile_review=mobile.MODEL_REVIEW,
        compute_units_checked=True,
        available_compute_units=10.0,
        approved_estimate_units=5.0,
    )


def test_fixed_order_and_soft_budget():
    assert tuple(name for name, _, _ in cfg.STAGES) == (
        "synthetic", "cnn", "dinov2", "terramind", "mobilenet", "fiveway", "router"
    )
    assert cfg.STAGE_SECONDS == 1980
    assert cfg.MAX_SECONDS == 2100
    assert cfg.proposal()["automatic_retry_or_resume"] is False


def test_exact_approval_set():
    cfg.validate_approval(**_approved())
    settings = _approved()
    del settings["stage_approvals"]["router"]
    with pytest.raises(PermissionError):
        cfg.validate_approval(**settings)


@pytest.mark.parametrize("field", ["approval", "reuse_approval", "mobile_review", "source_review"])
def test_missing_approval_or_review(field):
    settings = _approved()
    settings[field] = ""
    with pytest.raises(PermissionError):
        cfg.validate_approval(**settings)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, 11])
def test_invalid_estimated_units(value):
    settings = _approved()
    settings["approved_estimate_units"] = value
    with pytest.raises(ValueError):
        cfg.validate_approval(**settings)


def test_blank_stage_reference():
    settings = _approved()
    settings["stage_references"]["cnn"] = " "
    with pytest.raises(ValueError):
        cfg.validate_approval(**settings)
