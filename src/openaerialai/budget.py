"""Offline estimates only: no billing requests or cloud execution."""
from dataclasses import dataclass
from decimal import Decimal

D = Decimal

# Modal public price snapshot, USD per resource-hour, 2026-12-19.
# Reconfirm the actual price and account limits before submitting a job.
GPU_HOURLY = {
    "T4": D("0.5400"),
    "L4": D("0.7416"),
    "A10": D("0.9900"),
    "A100-40GB": D("2.1888"),
}
CPU_HOURLY = D("0.04716")  # per physical core
MEMORY_HOURLY = D("0.007992")  # per GiB


@dataclass(frozen=True)
class Estimate:
    gpu: str
    hours: Decimal
    physical_cores: Decimal
    memory_gib: Decimal
    margin: Decimal = D("0.25")

    def __post_init__(self) -> None:
        if self.gpu not in GPU_HOURLY:
            raise ValueError("Unsupported planning GPU")
        for name in ("hours", "physical_cores", "memory_gib", "margin"):
            value = getattr(self, name)
            if not value.is_finite() or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.hours == 0 or self.physical_cores == 0 or self.memory_gib == 0:
            raise ValueError("hours, cores and memory must be positive")

    @property
    def hourly_usd(self) -> Decimal:
        return (GPU_HOURLY[self.gpu] + self.physical_cores * CPU_HOURLY
                + self.memory_gib * MEMORY_HOURLY)

    @property
    def estimated_usd(self) -> Decimal:
        return self.hours * self.hourly_usd

    @property
    def reserved_usd(self) -> Decimal:
        return self.estimated_usd * (1 + self.margin)
