"""An offline plan explicitly barred from executing workloads."""
from decimal import Decimal
from pathlib import Path
from typing import Any
import tomllib

from .budget import Estimate
from .registry import load_sources


def build_plan(config: Path, registry: Path) -> dict[str, Any]:
    with config.open("rb") as stream:
        raw = tomllib.load(stream)
    job = raw["job"]
    spending = raw["budget"]
    if raw.get("execution", {}).get("enabled") is not False:
        raise ValueError("This release requires execution.enabled = false")
    if job.get("purpose") != "environmental_land_cover_research":
        raise ValueError("Unsupported research purpose")
    source_ids = job["sources"]
    if not isinstance(source_ids, list) or not source_ids or not all(isinstance(x, str) for x in source_ids):
        raise ValueError("Provide explicit source IDs")
    sources = load_sources(registry)
    if any(source_id not in sources for source_id in source_ids):
        raise ValueError("Unknown source IDs")
    result = Estimate(
        gpu=job["gpu"],
        hours=Decimal(str(job["max_hours"])),
        physical_cores=Decimal(str(job["physical_cores"])),
        memory_gib=Decimal(str(job["memory_gib"])),
        margin=Decimal(str(spending["reserve_fraction"])),
    )
    monthly_limit = Decimal(str(spending["monthly_limit_usd"]))
    prior_spend = Decimal(str(spending["prior_usage_usd"]))
    experiment_limit = Decimal(str(spending["experiment_limit_usd"]))
    for number in (monthly_limit, prior_spend, experiment_limit):
        if not number.is_finite() or number < 0:
            raise ValueError("Invalid budget")
    if monthly_limit > Decimal("30"):
        raise ValueError("Project planning limit exceeds $30/month")
    available = min(experiment_limit, max(Decimal("0"), monthly_limit - prior_spend))
    unreviewed = [source_id for source_id in source_ids if not sources[source_id].is_reviewed]
    return {
        "mode": "offline_plan_only",
        "execution_enabled": False,
        "gpu": result.gpu,
        "estimated_compute_usd": str(result.estimated_usd.quantize(Decimal("0.0001"))),
        "reserved_compute_usd": str(result.reserved_usd.quantize(Decimal("0.0001"))),
        "available_budget_usd": str(available),
        "fits_planning_budget": result.reserved_usd <= available,
        "unreviewed_sources": unreviewed,
        "requires_explicit_owner_approval": True,
        "note": "Estimate only; no data or cloud actions. Prices and billing need independent review.",
    }
