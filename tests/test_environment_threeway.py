"""Prepared, unexecuted tests of the fixed three-expert evaluation."""
import importlib.util
import unittest

from openaerialai import environment_gpu_plan as data
from openaerialai import environment_transfer_plan as dino
from openaerialai import environment_terramind_plan as terra
from openaerialai import environment_mobilenet_plan as mobile
from openaerialai import environment_threeway_plan as three
from openaerialai.environment_threeway import _triple_vote


class EnvironmentThreewayTests(unittest.TestCase):
    def test_mobile_plan(self):
        p = mobile.proposal()
        self.assertEqual(p["backbone"], "timm/mobilenetv3_small_100.lamb_in1k")
        self.assertEqual(p["trainable_head_parameters"], 3075)
        self.assertEqual(p["timm_version_required"], "1.0.15")
        self.assertEqual(len(p["backbone_weights_sha256"]), 64)
        self.assertTrue(p["backbone_frozen"])
        self.assertFalse(p["automatic_download"])
        with self.assertRaises(PermissionError):
            mobile.validate_approval(dino.APPROVAL, data.SOURCE_REVIEW, mobile.MODEL_REVIEW, "ref", True)

    def test_five_way_scope_and_approval(self):
        p = three.proposal()
        self.assertEqual(p["comparison"], ["dinov2", "terramind", "mobilenet", "fixed_dual", "fixed_triple"])
        self.assertEqual(p["fixed_dual_weights"], [0.5, 0.5])
        self.assertAlmostEqual(sum(p["fixed_triple_weights"]), 1.0)
        self.assertEqual(p["test_examples"], 180)
        self.assertEqual(p["source_image_size"], [16, 16])
        self.assertFalse(p["training"])
        self.assertEqual(p["new_trainable_parameters"], 0)
        args = [three.APPROVAL, data.SOURCE_REVIEW, dino.MODEL_REVIEW,
                terra.MODEL_REVIEW, mobile.MODEL_REVIEW, three.ARTIFACT_REVIEW, "ref", True]
        three.validate_approval(*args)
        for i in range(len(args)):
            bad = list(args)
            bad[i] = False if i == len(args) - 1 else ""
            with self.assertRaises((PermissionError, ValueError)):
                three.validate_approval(*bad)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch dependency")
    def test_fixed_equal_vote_on_fictional_probabilities(self):
        import torch
        a = torch.tensor([[0.7, 0.1, 0.2]])
        b = torch.tensor([[0.1, 0.3, 0.6]])
        c = torch.tensor([[0.2, 0.5, 0.3]])
        self.assertTrue(torch.allclose(_triple_vote(a.log(), b.log(), c.log(), torch).exp(),
                                       (a + b + c) / 3))
        with self.assertRaises(ValueError):
            _triple_vote(a.log(), b.log(), torch.cat([c, c]).log(), torch)
