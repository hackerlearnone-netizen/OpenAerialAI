"""GPU and resume policy shared by Arena and Maps."""

from openaerialai.adaptation import gpu_matches


def supported(name):
    return any(gpu_matches(key, name) for key in ("L4", "A100", "G4"))


def compatible(previous, current):
    old, new = dict(previous), dict(current)
    for item in (old, new):
        if not supported(item.pop("gpu", "")):
            return False
        if "torch" in item:
            item["torch"] = item["torch"].split("+")[0]
    return old == new
