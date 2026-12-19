"""Unexecuted tests for fixed plans and synthetic report fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from openaerialai import environment_gpu_plan as data
from openaerialai import environment_transfer_plan as dino
from openaerialai import environment_terramind_plan as terra
from openaerialai.environment_comparison import compare_completed_reports


def _fixture(cfg, accuracy, f1, seconds, gpu="NVIDIA L4"):
    return {
        "schema": "openaerialai/environment-transfer-report/1",
        "experiment_id": cfg.EXPERIMENT_ID,
        "archive_md5": data.ARCHIVE_MD5,
        "source": data.ARCHIVE_RECORD,
        "labels": list(data.LABELS),
        "seed": data.SEED,
        "counts": {name: dict.fromkeys(data.LABELS, n) for name, n in (
            ("train", data.TRAIN_PER_CLASS),
            ("validation", data.VALIDATION_PER_CLASS),
            ("test", data.TEST_PER_CLASS),
        )},
        "source_image_size": data.IMAGE_SIZE,
        "encoder_input_size": cfg.ENCODER_INPUT_SIZE,
        "backbone": cfg.MODEL_ID,
        "backbone_sha256": cfg.MODEL_SHA256,
        "backbone_frozen": True,
        "trainable_parameters": (cfg.FEATURE_SIZE + 1) * len(data.LABELS),
        "completed_epochs": cfg.HEAD_EPOCHS,
        "gpu": gpu,
        "elapsed_seconds": seconds,
        "test": {"accuracy": accuracy, "macro_f1": f1,
                 "sample_count": data.TEST_PER_CLASS * len(data.LABELS)},
    }


class EnvironmentComparisonTests(unittest.TestCase):
    def test_plan_and_separate_approval(self):
        p = terra.proposal()
        self.assertEqual(p["trainable_head_parameters"], 579)
        self.assertEqual(p["image_size"], [16, 16])
        self.assertEqual(p["input_modality"], "RGB")
        self.assertEqual(len(terra.MODEL_SHA256), 64)
        self.assertFalse(p["automatic_download"])
        self.assertEqual(p["max_epochs"], dino.HEAD_EPOCHS)
        self.assertEqual(p["soft_wall_time_limit_seconds"], dino.MAX_SECONDS)
        with self.assertRaises(PermissionError):
            terra.validate_approval(dino.APPROVAL, data.SOURCE_REVIEW, terra.MODEL_REVIEW, "ref", True)
        with self.assertRaises(PermissionError):
            terra.validate_approval(terra.APPROVAL, data.SOURCE_REVIEW, dino.MODEL_REVIEW, "ref", True)

    def test_comparison_only_complete_matched_reports(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.json", Path(folder) / "b.json"
            a.write_text(json.dumps(_fixture(dino, .7, .6, 20)))
            b.write_text(json.dumps(_fixture(terra, .8, .75, 30)))
            result = compare_completed_reports(a, b)
            self.assertAlmostEqual(result["terramind_minus_dinov2"]["accuracy_percentage_points"], 10)
            self.assertEqual(result["terramind_minus_dinov2"]["elapsed_seconds_same_gpu_only"], 10)
            self.assertIsNone(result["terramind_minus_dinov2"]["owner_reported_colab_units"])
            result = compare_completed_reports(a, b, dinov2_compute_units=1.0, terramind_compute_units=1.5)
            self.assertEqual(result["terramind_minus_dinov2"]["owner_reported_colab_units"], .5)
            changed = _fixture(terra, .8, .75, 30, gpu="NVIDIA A100-SXM4-40GB")
            b.write_text(json.dumps(changed))
            self.assertIsNone(compare_completed_reports(a, b)["terramind_minus_dinov2"]["elapsed_seconds_same_gpu_only"])
            changed["completed_epochs"] = 1
            b.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                compare_completed_reports(a, b)
