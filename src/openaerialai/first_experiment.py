"""Fixed, synthetic-only environmental training proposal; no cloud side effects."""
from decimal import Decimal
from typing import Any

D = Decimal
EXPERIMENT_ID = "synthetic-environmental-reference-v1"
APPROVAL_PHRASE = "APPROVE_ONE_SYNTHETIC_CPU_RUN"
CPU_CORES = 1.0
MEMORY_MIB = 1024
EXECUTION_SECONDS = 120
STARTUP_SECONDS = 120
SCALEDOWN_SECONDS = 5
ALGORITHM_SECONDS = 60
MAX_EPOCHS = 40
RESERVE_USD = D("0.25")
MONTHLY_LIMIT_USD = D("30")
CPU_PER_CORE_SECOND = D("0.0000131")
MEMORY_PER_GIB_SECOND = D("0.00000222")
PRICE_SOURCE = "https://modal.com/pricing"
PRICE_CHECKED = "2026-12-19"


def proposal() -> dict[str, Any]:
    """Return a static estimate; never queries a provider or starts work."""
    billed_seconds_estimate = EXECUTION_SECONDS + STARTUP_SECONDS + SCALEDOWN_SECONDS
    rate = D(str(CPU_CORES)) * CPU_PER_CORE_SECOND + (
        D(MEMORY_MIB) / D(1024)
    ) * MEMORY_PER_GIB_SECOND
    estimated = rate * D(billed_seconds_estimate)

    return {
        "experiment_id": EXPERIMENT_ID,
        "purpose": "Synthetic environmental training infrastructure smoke test",
        "data": "generated non-spatial aggregate reflectance; no external imagery",
        "device": "CPU only",
        "physical_cores": CPU_CORES,
        "memory_mib": MEMORY_MIB,
        "max_containers": 1,
        "max_epochs": MAX_EPOCHS,
        "algorithm_seconds": ALGORITHM_SECONDS,
        "execution_timeout_seconds": EXECUTION_SECONDS,
        "startup_timeout_seconds": STARTUP_SECONDS,
        "scaledown_seconds": SCALEDOWN_SECONDS,
        "configured_application_retries": 0,
        "estimated_resource_seconds": billed_seconds_estimate,
        "estimated_compute_usd": str(estimated.quantize(D("0.000001"))),
        "reserve_usd": str(RESERVE_USD),
        "monthly_project_limit_usd": str(MONTHLY_LIMIT_USD),
        "price_source": PRICE_SOURCE,
        "price_checked": PRICE_CHECKED,
        "estimate_not_hard_cap": True,
        "requires_owner_approval": True,
        "no_automatic_execution": True,
    }


def validate_approval(approval: str, remaining_usd: str, dashboard_verified: bool) -> Decimal:
    """Require an independently approved run and a manually verified budget."""
    if approval != APPROVAL_PHRASE:
        raise ValueError("No explicit approval for this one synthetic CPU experiment")
    if dashboard_verified is not True:
        raise ValueError("Verify the intended workspace, current pricing and spend limits first")
    try:
        remaining = D(remaining_usd)
    except (ArithmeticError, ValueError, TypeError) as exc:
        raise ValueError("Invalid remaining monthly budget") from exc
    if not remaining.is_finite() or not RESERVE_USD <= remaining <= MONTHLY_LIMIT_USD:
        raise ValueError("Remaining budget must cover the reserve and be at most $30")
    return remaining
