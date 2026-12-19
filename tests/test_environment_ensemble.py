"""Prepared, unexecuted tests for the fixed evaluation and synthetic fixtures."""
import importlib.util
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest

from openaerialai import environment_gpu_plan as data
from openaerialai import environment_transfer_plan as dino
from openaerialai import environment_terramind_plan as terra
from openaerialai import environment_ensemble_plan as plan
from openaerialai.environment_artifacts import head_sha256
from openaerialai.environment_ensemble import _soft_vote


class EnvironmentEnsembleTests(unittest.TestCase):
    def test_fixed_plan(self):
        p = plan.proposal()
        self.assertEqual(p["expert_vote_weights"], [0.5, 0.5])
        self.assertEqual(p["source_image_size"], [16, 16])
        self.assertEqual(p["new_trainable_parameters"], 0)
        self.assertEqual(p["test_examples"], 180)
        self.assertFalse(p["training"])
        self.assertFalse(p["automatic_download"])
        self.assertFalse(p["export_per_image_predictions_or_embeddings"])

    def test_approval_is_separate(self):
        args = [plan.APPROVAL, data.SOURCE_REVIEW, dino.MODEL_REVIEW,
                terra.MODEL_REVIEW, plan.ARTIFACT_REVIEW, "ref", True]
        plan.validate_approval(*args)
        for index, invalid in [(0, dino.APPROVAL), (1, ""), (2, ""), (3, ""),
                               (4, ""), (5, ""), (6, False)]:
            invalid_args = list(args)
            invalid_args[index] = invalid
            with self.assertRaises((PermissionError, ValueError)):
                plan.validate_approval(*invalid_args)

    def test_head_digest_is_exact_file_identity(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "best_head.pt"
            path.write_bytes(b"synthetic fixture; not a serialized checkpoint")
            self.assertEqual(head_sha256(path, monotonic() + 1),
                             sha256(path.read_bytes()).hexdigest())
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                head_sha256(path, monotonic() + 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch dependency")
    def test_soft_vote_on_fictional_probabilities(self):
        import torch
        a = torch.tensor([[0.7, 0.1, 0.2], [0.1, 0.6, 0.3]])
        b = torch.tensor([[0.1, 0.3, 0.6], [0.2, 0.4, 0.4]])
        combined = _soft_vote(a.log(), b.log(), torch).exp()
        self.assertTrue(torch.allclose(combined, (a + b) / 2))
        with self.assertRaises(ValueError):
            _soft_vote(a.log(), b[:1].log(), torch)
