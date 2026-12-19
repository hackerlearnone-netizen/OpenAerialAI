import unittest

from openaerialai.first_experiment import MAX_EPOCHS
from openaerialai.synthetic_training import (
    FEATURES, LABELS, TRAIN_PER_CLASS, TRAIN_SEED, _split,
    train_fixed_synthetic_experiment,
)


class SyntheticTrainingTests(unittest.TestCase):
    def test_generator_is_reproducible(self):
        a = _split(TRAIN_SEED, TRAIN_PER_CLASS, 0.04)
        b = _split(TRAIN_SEED, TRAIN_PER_CLASS, 0.04)
        self.assertEqual(a, b)
        self.assertEqual(len(a), len(LABELS) * TRAIN_PER_CLASS)
        for row in a:
            self.assertEqual(len(row.features), len(FEATURES))
            self.assertTrue(all(0 <= x <= 1 for x in row.features))

    def test_report_has_checkpoint_and_metrics(self):
        # This test actually trains locally; DO NOT execute before owner approval.
        report = train_fixed_synthetic_experiment()
        self.assertGreater(report["completed_epochs"], 0)
        self.assertLessEqual(report["completed_epochs"], MAX_EPOCHS)
        self.assertIn(report["status"], {"complete", "stopped_at_time_limit"})
        self.assertEqual(len(report["checkpoint"]["weights"]), len(LABELS))
        self.assertEqual(report["test"]["sample_count"], 120)
        self.assertTrue(0 <= report["test"]["macro_f1"] <= 1)
        self.assertTrue(0 <= report["test"]["accuracy"] <= 1)
