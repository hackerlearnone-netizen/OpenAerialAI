"""Written, unexecuted checks restricted to fixed plans and fictional tensors."""
import importlib.util
import unittest
from time import monotonic

from openaerialai import environment_gpu_plan as data
from openaerialai import environment_transfer_plan as dino
from openaerialai import environment_terramind_plan as terra
from openaerialai import environment_mobilenet_plan as mobile
from openaerialai import environment_threeway_plan as reference
from openaerialai import environment_router_plan as plan
from openaerialai.environment_router import _gate_features, _gate_split_indices, _fit_gate
from openaerialai.environment_artifacts import test_split_sha256 as _test_split_sha256, validation_split_sha256


class EnvironmentRouterTests(unittest.TestCase):
    def test_scope_and_plan(self):
        p = plan.proposal()
        self.assertEqual(p["new_trainable_parameters"], 21)
        self.assertEqual(p["gate_training_examples"], 120)
        self.assertEqual(p["gate_development_examples"], 60)
        self.assertEqual(p["test_examples"], 180)
        self.assertEqual(p["test_experts_per_sample"], 1)
        self.assertEqual(p["source_image_size"], [16, 16])
        self.assertTrue(p["expert_parameters_frozen"])
        self.assertFalse(p["automatic_download"])
        self.assertFalse(p["export_per_image_predictions_embeddings_or_routes"])

    def test_separate_approval(self):
        args = [plan.APPROVAL, data.SOURCE_REVIEW, dino.MODEL_REVIEW, terra.MODEL_REVIEW,
                mobile.MODEL_REVIEW, plan.ARTIFACT_REVIEW, "ref", True]
        plan.validate_approval(*args)
        for index in range(len(args)):
            bad = list(args)
            bad[index] = False if index == len(args) - 1 else ""
            with self.assertRaises((PermissionError, ValueError)):
                plan.validate_approval(*bad)
        args[0] = reference.APPROVAL
        with self.assertRaises(PermissionError):
            plan.validate_approval(*args)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch dependency")
    def test_fixed_fixture_features_gate_and_split(self):
        import torch
        n = data.VALIDATION_PER_CLASS * len(data.LABELS)
        x = torch.zeros((n, 3, data.IMAGE_SIZE, data.IMAGE_SIZE), dtype=torch.uint8)
        y = torch.tensor([i for i in range(len(data.LABELS))
                          for _ in range(data.VALIDATION_PER_CLASS)], dtype=torch.long)
        x[:, 0] = 128
        features = _gate_features(x, torch)
        self.assertEqual(tuple(features.shape), (n, 6))
        self.assertTrue(torch.allclose(features[:, 0], torch.full((n,), 128 / 255)))
        self.assertTrue(torch.all(features[:, 3:] == 0))
        ti, di = _gate_split_indices(y, torch)
        self.assertEqual(len(ti), 120)
        self.assertEqual(len(di), 60)
        self.assertFalse(set(ti.tolist()) & set(di.tolist()))
        self.assertEqual(len(set(ti.tolist()) | set(di.tolist())), n)
        self.assertNotEqual(_test_split_sha256(x, y, torch), validation_split_sha256(x, y, torch))
        # Fictional categorical log-probabilities, not pretrained model outputs.
        fake = [torch.full((n, 3), 1 / 3).log() for _ in range(3)]
        gate, center, scale, epoch, history = _fit_gate(x, y, fake, torch, monotonic() + 30)
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 21)
        self.assertTrue(all(not p.requires_grad for p in gate.parameters()))
        self.assertEqual(len(history), plan.GATE_EPOCHS)
        self.assertTrue(1 <= epoch <= plan.GATE_EPOCHS)
        self.assertEqual(tuple(center.shape), (6,))
        self.assertTrue(torch.all(scale > 0))
