"""Written but unexecuted checks; no ML dependencies or network needed."""
import unittest

from openaerialai import environment_gpu_plan as data
from openaerialai import environment_transfer_plan as plan


class EnvironmentTransferPlanTests(unittest.TestCase):
    def test_fixed_proposal(self):
        p = plan.proposal()
        self.assertEqual(p["image_size"], [16, 16])
        self.assertEqual(p["labels"], list(data.LABELS))
        self.assertEqual(p["training_examples"], 900)
        self.assertEqual(p["backbone"], "facebook/dinov2-small")
        self.assertTrue(p["backbone_frozen"])
        self.assertEqual(p["trainable_head_parameters"], 1155)
        self.assertEqual(len(p["backbone_weights_sha256"]), 64)
        self.assertFalse(p["automatic_download"])
        self.assertFalse(p["export_backbone_or_embeddings"])

    def test_separate_approval(self):
        for args in [
            (data.APPROVAL, data.SOURCE_REVIEW, plan.MODEL_REVIEW, "ref", True),
            (plan.APPROVAL, "", plan.MODEL_REVIEW, "ref", True),
            (plan.APPROVAL, data.SOURCE_REVIEW, "", "ref", True),
            (plan.APPROVAL, data.SOURCE_REVIEW, plan.MODEL_REVIEW, "", True),
            (plan.APPROVAL, data.SOURCE_REVIEW, plan.MODEL_REVIEW, "ref", False),
        ]:
            with self.assertRaises((PermissionError, ValueError)):
                plan.validate_approval(*args)
        plan.validate_approval(plan.APPROVAL, data.SOURCE_REVIEW, plan.MODEL_REVIEW, "ref", True)
