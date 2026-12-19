"""Static regression tests, written but not executed for 0.11.0."""
import pytest
from openaerialai import environment_runtime as runtime


def test_rejects_reported_incompatible_torchgeo_before_import(monkeypatch):
    versions = {"terratorch": "1.2.5", "torchgeo": "0.10.1", "timm": "1.0.15"}
    monkeypatch.setattr(runtime, "version", versions.__getitem__)
    with pytest.raises(RuntimeError, match="0.8.1"):
        runtime.require_terra_runtime()
