"""Written tests only; do not run without project-owner permission."""

import unittest
from openaerialai import environment_gpu_plan as plan
from openaerialai.environment_gpu import _candidate_label, _metrics


class EnvironmentalGpuPlanTests(unittest.TestCase):
    def test_scope_and_resources(self):
        p = plan.proposal()
        self.assertEqual(p["supported_gpu"], ["L4", "A100"])
        self.assertTrue(p["requires_owner_approval"])
        self.assertTrue(p["requires_source_review"])
        self.assertFalse(p["automatic_download"])
        self.assertEqual(p["training_examples"], 900)

    def test_requires_all_confirmations(self):
        for approval, source, ref, compute in [
            ("", plan.SOURCE_REVIEW, "ref", True),
            (plan.APPROVAL, "", "ref", True),
            (plan.APPROVAL, plan.SOURCE_REVIEW, "", True),
            (plan.APPROVAL, plan.SOURCE_REVIEW, "ref", False),
        ]:
            with self.assertRaises((PermissionError, ValueError)):
                plan.validate_approval(approval, source, ref, compute)

    def test_only_fixed_natural_labels(self):
        self.assertEqual(_candidate_label("2750/Forest/Forest_1.jpg"), "Forest")
        self.assertEqual(_candidate_label("2750/SeaLake/SeaLake_12.jpg"), "SeaLake")
        self.assertIsNone(_candidate_label("2750/Other/Other_1.jpg"))
        self.assertIsNone(_candidate_label("../Forest/Forest_1.jpg"))
        self.assertIsNone(_candidate_label("2750/Forest/other.jpg"))

    def test_metrics_fixture(self):
        result = _metrics([[3, 0, 0], [0, 3, 0], [0, 0, 3]], 0.0, 9)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)
