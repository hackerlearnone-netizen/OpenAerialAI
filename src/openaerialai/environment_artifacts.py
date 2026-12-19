"""Identity checks for fixed environmental pilot artifacts.

These digests are reproducibility checks, not signatures or evidence that
a file is trustworthy. Only use reviewed, locally generated run artifacts.
"""
from hashlib import sha256
from pathlib import Path
from typing import Any

from . import environment_gpu_plan as data
from .environment_gpu import _deadline_guard

MAX_HEAD_BYTES = 128 * 1024


def head_sha256(path: Path, deadline: float) -> str:
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_HEAD_BYTES:
        raise ValueError("Expected a small, locally produced best_head.pt.")
    digest = sha256()
    with path.open("rb") as stream:
        while True:
            _deadline_guard(deadline)
            block = stream.read(64 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _coarse_split_sha256(x: Any, y: Any, torch: Any, per_class: int, prefix: bytes) -> str:
    count = len(data.LABELS) * per_class
    if (tuple(x.shape) != (count, 3, data.IMAGE_SIZE, data.IMAGE_SIZE)
            or x.dtype != torch.uint8 or tuple(y.shape) != (count,)
            or y.dtype != torch.long or x.device.type != "cpu" or y.device.type != "cpu"):
        raise ValueError("Expected the fixed CPU coarse split.")
    labels = y.tolist()
    if labels != [i for i in range(len(data.LABELS)) for _ in range(per_class)]:
        raise ValueError("Unexpected split label order.")
    digest = sha256(prefix)
    digest.update(x.contiguous().numpy().tobytes(order="C"))
    digest.update(bytes(labels))
    return digest.hexdigest()


def test_split_sha256(x: Any, y: Any, torch: Any) -> str:
    """Hash the exact ordered coarse test tensors, never save the tensors."""
    return _coarse_split_sha256(
        x, y, torch, data.TEST_PER_CLASS, b"openaerialai-fixed-test-split-v1\0"
    )


def validation_split_sha256(x: Any, y: Any, torch: Any) -> str:
    """Independent identity for the ordered existing validation split."""
    return _coarse_split_sha256(
        x, y, torch, data.VALIDATION_PER_CLASS, b"openaerialai-fixed-validation-split-v1\0"
    )
