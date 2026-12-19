"""Offline comparison of completed, fixed environmental pilot reports.

This module reads aggregate JSON metrics only; it does not load weights or
images, train, use an accelerator, submit jobs, or select a deployable model.
"""
from pathlib import Path
from math import isfinite
import json
import re
from typing import Any

from . import environment_gpu_plan as data
from . import environment_transfer_plan as dino
from . import environment_terramind_plan as terra

MAX_REPORT_BYTES = 64 * 1024


def _read(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file() or not 0 < p.stat().st_size <= MAX_REPORT_BYTES:
        raise ValueError("Supply a completed aggregate report.json from the corresponding pilot.")
    result = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON report object.")
    return result


def _number(value: Any, label: str, *, minimum: float = 0.0,
            maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {label}")
    n = float(value)
    if not isfinite(n) or n < minimum or (maximum is not None and n > maximum):
        raise ValueError(f"Invalid {label}")
    return n


def _validate(report: dict, cfg: Any) -> dict:
    counts = {
        split: {label: size for label in data.LABELS}
        for split, size in (
            ("train", data.TRAIN_PER_CLASS),
            ("validation", data.VALIDATION_PER_CLASS),
            ("test", data.TEST_PER_CLASS),
        )
    }
    expected = {
        "schema": "openaerialai/environment-transfer-report/1",
        "experiment_id": cfg.EXPERIMENT_ID,
        "archive_md5": data.ARCHIVE_MD5,
        "source": data.ARCHIVE_RECORD,
        "labels": list(data.LABELS),
        "seed": data.SEED,
        "counts": counts,
        "source_image_size": data.IMAGE_SIZE,
        "encoder_input_size": cfg.ENCODER_INPUT_SIZE,
        "backbone": cfg.MODEL_ID,
        "backbone_sha256": cfg.MODEL_SHA256,
        "backbone_frozen": True,
        "trainable_parameters": (cfg.FEATURE_SIZE + 1) * len(data.LABELS),
        "completed_epochs": cfg.HEAD_EPOCHS,
    }
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("Report does not match the expected fixed split/model/completed workload.")
    metrics = report.get("test")
    if not isinstance(metrics, dict) or metrics.get("sample_count") != data.TEST_PER_CLASS * len(data.LABELS):
        raise ValueError("Missing fixed held-out metrics.")
    if not isinstance(report.get("gpu"), str) or not report["gpu"]:
        raise ValueError("Missing GPU metadata.")
    return {
        "backbone": cfg.MODEL_ID,
        "gpu": report["gpu"],
        "accuracy": _number(metrics.get("accuracy"), "accuracy", maximum=1),
        "macro_f1": _number(metrics.get("macro_f1"), "macro_f1", maximum=1),
        "elapsed_seconds": _number(report.get("elapsed_seconds"), "elapsed_seconds"),
        "trainable_parameters": expected["trainable_parameters"],
    }


def compare_completed_reports(
    dinov2_report: str | Path, terramind_report: str | Path, *,
    dinov2_compute_units: float | None = None,
    terramind_compute_units: float | None = None,
) -> dict:
    """Compare completed reports after actual approved runs; units are owner readings."""
    raw_a, raw_b = _read(dinov2_report), _read(terramind_report)
    a = _validate(raw_a, dino)
    b = _validate(raw_b, terra)
    split_a, split_b = raw_a.get("test_split_sha256"), raw_b.get("test_split_sha256")
    if split_a is not None or split_b is not None:
        if not isinstance(split_a, str) or not re.fullmatch(r"[0-9a-f]{64}", split_a) or split_a != split_b:
            raise ValueError("The completed runs do not report the same ordered test split.")
    a["reported_colab_units"] = None if dinov2_compute_units is None else _number(
        dinov2_compute_units, "DINOv2 compute units"
    )
    b["reported_colab_units"] = None if terramind_compute_units is None else _number(
        terramind_compute_units, "TerraMind compute units"
    )
    same_gpu = a["gpu"] == b["gpu"]
    return {
        "dinov2": a,
        "terramind": b,
        "terramind_minus_dinov2": {
            "accuracy_percentage_points": 100 * (b["accuracy"] - a["accuracy"]),
            "macro_f1_percentage_points": 100 * (b["macro_f1"] - a["macro_f1"]),
            "elapsed_seconds_same_gpu_only": b["elapsed_seconds"] - a["elapsed_seconds"] if same_gpu else None,
            "owner_reported_colab_units": b["reported_colab_units"] - a["reported_colab_units"]
            if a["reported_colab_units"] is not None and b["reported_colab_units"] is not None else None,
        },
        "same_reported_gpu": same_gpu,
        "matching_test_split_digest": split_a == split_b if split_a is not None else None,
        "limitations": [
            "Single small random hold-out, not a geographic independent benchmark.",
            "Same source information and head schedule; backbones, feature widths and tokenization differ.",
            "Elapsed seconds include local setup/loading and are not equivalent to billed time.",
            "Colab units are manual readings, not independently verified by this program.",
            "Do not tune or select final models repeatedly using this hold-out.",
        ],
    }
