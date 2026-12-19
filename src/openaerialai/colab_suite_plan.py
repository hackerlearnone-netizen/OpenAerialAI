"""Static, fixed seven-stage Colab plan; no runtime I/O or ML imports."""
from math import isfinite
from typing import Any

from . import first_experiment as synthetic
from . import environment_gpu_plan as cnn
from . import environment_transfer_plan as dino
from . import environment_terramind_plan as terra
from . import environment_mobilenet_plan as mobile
from . import environment_threeway_plan as five
from . import environment_router_plan as router

SUITE_ID = "openaerialai-fixed-colab-environment-suite-v1"
APPROVAL = "APPROVE_ONE_FIXED_COLAB_SUITE"
REUSE_APPROVAL = "APPROVE_VERIFIED_SAME_SUITE_ARTIFACT_REUSE"
PREFLIGHT_SECONDS = 120
NOTEBOOK_SETUP_SECONDS = 900
STAGES = (
    ("synthetic", synthetic.APPROVAL_PHRASE, synthetic.ALGORITHM_SECONDS),
    ("cnn", cnn.APPROVAL, cnn.MAX_SECONDS),
    ("dinov2", dino.APPROVAL, dino.MAX_SECONDS),
    ("terramind", terra.APPROVAL, terra.MAX_SECONDS),
    ("mobilenet", mobile.APPROVAL, mobile.MAX_SECONDS),
    ("fiveway", five.APPROVAL, five.MAX_SECONDS),
    ("router", router.APPROVAL, router.MAX_SECONDS),
)
STAGE_SECONDS = sum(seconds for _, _, seconds in STAGES)
MAX_SECONDS = PREFLIGHT_SECONDS + STAGE_SECONDS


def proposal() -> dict[str, Any]:
    return {
        "suite_id": SUITE_ID,
        "provider": "Colab",
        "order": [{"stage": name, "soft_seconds": seconds} for name, _, seconds in STAGES],
        "stage_soft_seconds_total": STAGE_SECONDS,
        "preflight_soft_seconds": PREFLIGHT_SECONDS,
        "overall_soft_seconds": MAX_SECONDS,
        "optional_notebook_setup_seconds": NOTEBOOK_SETUP_SECONDS,
        "notebook_total_planned_seconds": NOTEBOOK_SETUP_SECONDS + MAX_SECONDS,
        "supported_gpu": list(cnn.SUPPORTED_GPU),
        "standalone_dual_omitted": "five-way already computes the exact fixed dual vote",
        "requires_separate_stage_approvals": True,
        "requires_explicit_same_suite_reuse_approval": True,
        "requires_actual_owner_colab_usage_review": True,
        "automatic_installation": False,
        "automatic_download": False,
        "automatic_upload": False,
        "automatic_retry_or_resume": False,
    }


def validate_approval(
    *, approval: str, reuse_approval: str, stage_approvals: dict[str, str],
    stage_references: dict[str, str], source_review: str, dino_review: str,
    terra_review: str, mobile_review: str, compute_units_checked: bool,
    available_compute_units: float, approved_estimate_units: float,
) -> None:
    if approval != APPROVAL or reuse_approval != REUSE_APPROVAL:
        raise PermissionError("Obtain explicit approval of the exact suite and verified same-run artifact reuse.")
    expected = {name: phrase for name, phrase, _ in STAGES}
    if not isinstance(stage_approvals, dict) or stage_approvals != expected:
        raise PermissionError("Every fixed stage must have its own actual owner approval.")
    if not isinstance(stage_references, dict) or set(stage_references) != set(expected):
        raise ValueError("Provide one non-sensitive approval reference per stage.")
    for ref in stage_references.values():
        if not isinstance(ref, str) or not ref.strip() or len(ref) > 200:
            raise ValueError("Approval references must be nonempty and at most 200 characters.")
    if (source_review != cnn.SOURCE_REVIEW or dino_review != dino.MODEL_REVIEW
            or terra_review != terra.MODEL_REVIEW or mobile_review != mobile.MODEL_REVIEW):
        raise PermissionError("Review the exact dataset and three model sources and applicable terms.")
    if compute_units_checked is not True:
        raise PermissionError("Verify Colab GPU, actual unit balance and expected suite expenditure.")
    for value in (available_compute_units, approved_estimate_units):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            raise ValueError("Enter positive finite owner-reviewed Colab unit amounts.")
    if approved_estimate_units > available_compute_units:
        raise ValueError("Approved estimated usage exceeds available units.")
