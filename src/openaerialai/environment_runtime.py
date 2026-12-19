"""Runtime dependency guard for the fixed TerraMind experiments.

No ML imports at module import. Call only after the existing approval gates.
"""
from importlib.metadata import version

from .environment_terramind_plan import TERRATORCH_VERSION, TORCHGEO_VERSION
from .environment_mobilenet_plan import TIMM_VERSION


def require_terra_runtime() -> dict[str, str]:
    """Reject the reported TorchGeo 0.10 API break before importing TerraTorch."""
    expected = {"terratorch": TERRATORCH_VERSION, "torchgeo": TORCHGEO_VERSION,
                "timm": TIMM_VERSION}
    found = {name: version(name) for name in expected}
    if found != expected:
        raise RuntimeError(f"Fixed TerraMind runtime requires {expected}; found {found}.")
    # The tagged TerraTorch 1.2.5 factory imports both functions from this
    # module. Metadata alone cannot establish that the import actually works.
    from torchgeo.trainers.utils import extract_backbone, load_state_dict
    from terratorch.registry import BACKBONE_REGISTRY
    if not callable(extract_backbone) or not callable(load_state_dict) or not callable(BACKBONE_REGISTRY.build):
        raise RuntimeError("Required TerraTorch/TorchGeo APIs unavailable.")
    return found
