"""Interpretable reference for aggregate environmental reflectance, not a model."""
from dataclasses import dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class ReflectanceSummary:
    red: float
    near_infrared: float
    green: float
    clear_fraction: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ReflectanceSummary":
        # No geographical coordinates, individual objects, or unstructured input.
        allowed = {"red", "near_infrared", "green", "clear_fraction"}
        if set(raw) != allowed:
            raise ValueError("Expected aggregate red, near_infrared, green, clear_fraction only")
        for key, value in raw.items():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{key} must be a finite fraction in [0,1]")
        return cls(**raw)


def _normalized_difference(a: float, b: float) -> float | None:
    denominator = a + b
    return None if denominator <= 1e-12 else (a - b) / denominator


def reference_indices(sample: ReflectanceSummary) -> dict[str, Any]:
    """Compute illustrative indices from non-spatial summary values.

    Index of aggregate means is not the mean of pixel-level indices.
    The quality cutoff is a draft heuristic, not an empirically calibrated threshold.
    """
    if sample.clear_fraction < 0.8:
        return {"status": "insufficient_quality", "ndvi": None, "ndwi": None,
                "note": "Reference abstains on summaries with low clear_fraction."}
    ndvi = _normalized_difference(sample.near_infrared, sample.red)
    ndwi = _normalized_difference(sample.green, sample.near_infrared)
    return {
        "status": "reference_only" if ndvi is not None and ndwi is not None else "partial",
        "ndvi": ndvi,
        "ndwi": ndwi,
        "note": "Mathematical aggregate indices, not a land-cover label or measurement of truth.",
    }
