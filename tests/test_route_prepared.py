import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("prepared", Path(__file__).parents[1] / "tools/route_prepared.py")
prepared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepared)


@pytest.mark.parametrize("task", prepared.PROTOCOLS)
def test_selects_supported_family(task):
    records = prepared.read(prepared.RELEASE / "manifest.json")["models"]
    example = next(r for r in records.values() if r["task"] == task)
    batch = np.zeros((2, *example["shape"]))
    channels = prepared.PROTOCOLS[task][2]
    result = prepared.route(batch, channels, example["source"] if channels == "NDVI" else None)
    assert result["task"] == task
    candidates = result["candidates"]
    assert 1 <= len(candidates) <= 3
    assert candidates[0]["reference"] == result["reference"]
    assert all(not records[r["reference"]]["head_only"] for r in candidates)
    scores = [r["validation"] for r in candidates]
    assert scores == sorted(scores, reverse=task != "thermal")


@pytest.mark.parametrize("shape,channels,source,value", [
    ((1, 1, 46), "NDVI", None, 0),
    ((1, 1, 46), "NDVI", "Crop", 2),
    ((1, 2, 64, 64), "VH,VV", None, 0),
    ((1, 2, 64, 64), "VV,VH", "Crop", 0),
    ((1, 1, 256, 320), "gray8", None, 256),
    ((1, 3, 224, 224), "RGB", None, 0),
    ((1, 5, 96), "dx,dy,dz,radius_scaled,height_scaled", None, np.nan),
])
def test_abstains_on_ambiguous_or_invalid_input(shape, channels, source, value):
    with pytest.raises(ValueError):
        prepared.route(np.full(shape, value), channels, source)
