"""Private inference. Keep Auto01 prediction heads and fit a balanced RGB gate."""

import hashlib
import json
from pathlib import Path

import torch
from auto_e2e import RGB, load_candidate
from safetensors.torch import load_file
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

SOURCE = "b88944b4d1d8ef538a9901d13f74c56d79264b0328b78950da4b20bb76825efd"
RUN = "auto-v1/runs/auto02"
BASE = "auto-v1/runs/auto01"


def fit(bank):
    if bank.ndim != 3 or len(bank) != len(RGB) or not torch.isfinite(bank).all():
        raise ValueError("Expected balanced finite training references")
    x = F.normalize(bank.double().cpu().flatten(0, 1), dim=1)
    center = x.mean(0)
    x = x - center
    y = torch.eye(len(RGB), dtype=x.dtype).repeat_interleave(bank.shape[1], 0)
    scatter = x.T @ x
    weights = torch.linalg.solve(
        scatter + 0.1 * torch.eye(x.shape[1], dtype=x.dtype), x.T @ y
    )
    # torch.linalg.solve can return column-major storage. Safetensors needs row-major.
    return {
        "center": center.float().contiguous(),
        "weights": weights.float().contiguous(),
    }


def route(z, params):
    scores = (F.normalize(z.float(), dim=1) - params["center"]) @ params["weights"]
    return [
        RGB[k] if ok else None
        for k, ok in zip(
            scores.argmax(1).tolist(),
            torch.isfinite(scores).all(1).tolist(),
            strict=True,
        )
    ]


class Ridge:
    def __init__(self, gate, params):
        self.gate, self.params = gate, params

    def __call__(self, x):
        return route(self.gate.encoder(x), self.params)


def read_json(path):
    return json.loads(path.read_bytes())


def install(system, out):
    policy = read_json(out / "policy.json")
    file = out / "ridge.safetensors"
    if policy["sha256"] != digest(file) or policy["choice"] not in (
        "ridge",
        "original",
    ):
        raise ValueError("Invalid routing policy")
    if policy["choice"] == "ridge":
        system.gate = Ridge(
            system.gate, load_file(str(file), device=str(system.device))
        )
    return system


def verify(folder, expected):
    manifest = folder / "manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
        raise ValueError("Private bundle identity mismatch")
    record = read_json(manifest)
    if record.get("format") != "OpenAerialAI-private-rc1" or not record["files"]:
        raise ValueError("Unsupported bundle")
    for rel, sha in record["files"].items():
        path = folder / rel
        if not path.resolve().is_relative_to(folder.resolve()) or digest(path) != sha:
            raise ValueError("Invalid private bundle file: " + rel)
    return record


class OpenAerialAI:
    def __init__(self, system):
        self.system = system

    def predict(self, images):
        if isinstance(images, (str, Path)):
            from PIL import Image

            with Image.open(images) as image:
                if image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
                    raise ValueError(
                        "Only single-frame RGB files. Pass prepared HLS as a tensor."
                    )
                pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
                tensor = pixels.view(image.height, image.width, 3).permute(2, 0, 1)
            return self.system.predict([tensor])[0]
        if isinstance(images, torch.Tensor) and images.ndim == 3:
            return self.system.predict([images])[0]
        return self.system.predict(images)

    @classmethod
    def from_pretrained(cls, folder, *, sha256, device="cpu"):
        root = Path(folder)
        verify(root, sha256)
        return cls(install(load_candidate(root, SOURCE, device), root / RUN))
