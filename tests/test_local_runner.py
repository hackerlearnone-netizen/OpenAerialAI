"""Written tests only. Do not run without project-owner permission."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openaerialai.local_runner import CPU_APPROVAL, local_proposal, run_local_synthetic
from openaerialai.first_experiment import EXPERIMENT_ID


class LocalRunnerTests(unittest.TestCase):
    def test_all_providers_are_cpu_only_and_no_modal(self):
        for provider in ("local", "colab", "kaggle"):
            plan = local_proposal(provider)
            self.assertEqual(plan["provider"], provider)
            self.assertEqual(plan["device"], "CPU only")
            self.assertFalse(plan["modal_api"])
            self.assertTrue(plan["requires_owner_approval"])

    def test_reject_unapproved_run_before_creating_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory) / "artifacts"
            with self.assertRaises(PermissionError):
                run_local_synthetic(provider="local", approval="", approval_reference="",
                                    output_root=expected)
            self.assertFalse(expected.exists())

    def test_reject_empty_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory) / "artifacts"
            with self.assertRaises(ValueError):
                run_local_synthetic(provider="colab", approval=CPU_APPROVAL,
                                    approval_reference="", output_root=expected)
            self.assertFalse(expected.exists())

    def test_artifacts_use_shared_training_result(self):
        # This test uses a stub, not real training.
        with tempfile.TemporaryDirectory() as directory, patch(
            "openaerialai.synthetic_training.train_fixed_synthetic_experiment",
            return_value={"experiment_id": EXPERIMENT_ID, "status": "complete"},
        ) as trainer:
            output = run_local_synthetic(
                provider="kaggle", approval=CPU_APPROVAL,
                approval_reference="approved test fixture", output_root=directory,
            )
            trainer.assert_called_once()
            self.assertTrue((output / "proposal.json").is_file())
            self.assertTrue((output / "report.json").is_file())
            self.assertTrue((output / "status.txt").is_file())
