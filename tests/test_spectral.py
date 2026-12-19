import unittest
from openaerialai.spectral import ReflectanceSummary, reference_indices


class SpectralTests(unittest.TestCase):
    def test_synthetic_reference(self):
        sample = ReflectanceSummary.from_dict({
            "red": 0.2, "near_infrared": 0.6, "green": 0.3, "clear_fraction": 0.95
        })
        result = reference_indices(sample)
        self.assertAlmostEqual(result["ndvi"], 0.5)
        self.assertAlmostEqual(result["ndwi"], -1 / 3)
        self.assertEqual(result["status"], "reference_only")

    def test_abstain_low_quality(self):
        sample = ReflectanceSummary.from_dict({
            "red": 0.1, "near_infrared": 0.4, "green": 0.3, "clear_fraction": 0.1
        })
        self.assertIsNone(reference_indices(sample)["ndvi"])

    def test_zero_denominator_is_not_number(self):
        sample = ReflectanceSummary.from_dict({
            "red": 0.0, "near_infrared": 0.0, "green": 0.0, "clear_fraction": 1.0
        })
        self.assertIsNone(reference_indices(sample)["ndvi"])

    def test_reject_unknown_fields(self):
        with self.assertRaises(ValueError):
            ReflectanceSummary.from_dict({
                "red": 0.1, "near_infrared": 0.5, "green": 0.2, "clear_fraction": 1,
                "extra": "invalid"
            })
