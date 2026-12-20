"""Typed scene-level expert families. Empty families never fall back to RGB."""
from dataclasses import dataclass
import re


def gpu_matches(expected, name):
    pattern = {"G4": r"\bRTX PRO 6000 BLACKWELL\b", "T4": r"\bT4\b", "L4": r"\bL4\b",
               "A100": r"\bA100\b", "H100": r"\bH100\b", "B200": r"\bB200\b"}
    return expected in pattern and bool(re.search(pattern[expected], name.upper()))


FAMILIES = ("satellite_rgb", "aerial_rgb", "drone_rgb", "multispectral", "hyperspectral",
            "thermal", "sar", "lidar", "panchromatic", "temporal")


@dataclass(frozen=True)
class Expert:
    name: str
    loader: object
    feature_fn: object

    def __post_init__(self):
        if not self.name.isidentifier() or not callable(self.loader) or not callable(self.feature_fn):
            raise ValueError("An expert needs a name, a loader and a feature function.")


class Families:
    def __init__(self):
        self._members = {name: {} for name in FAMILIES}

    def register(self, family, expert):
        group = self._members[family]
        if not isinstance(expert, Expert) or expert.name in group or len(group) >= 3:
            raise ValueError("Register up to three distinct experts per family.")
        group[expert.name] = expert

    def select(self, family, names=None):
        group = self._members[family]
        keys = tuple(group if names is None else names)
        if not keys or len(set(keys)) != len(keys) or not set(keys) <= group.keys():
            raise ValueError("Unsupported family or invalid expert selection.")
        return tuple(group[k] for k in keys)

    def inventory(self):
        return {k: tuple(g) for k, g in self._members.items()}

    def cascade(self, family, primary, secondary, batch, predict, threshold):
        """predict(expert, rows) returns calibrated probabilities for the same labels."""
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid probability threshold.")
        first, second = self.select(family, (primary, secondary))
        scores = predict(first, batch).clone()
        if scores.ndim != 2 or len(scores) != len(batch) or not scores.isfinite().all():
            raise ValueError("Invalid primary scores.")
        mask = scores.max(1).values < threshold
        if mask.any():
            other = predict(second, batch[mask])
            if other.shape != scores[mask].shape or not other.isfinite().all():
                raise ValueError("Incompatible secondary scores.")
            scores[mask] = (scores[mask] + other) / 2
        return scores, {primary: len(batch), secondary: int(mask.sum())}
