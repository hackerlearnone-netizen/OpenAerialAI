import unittest

from openaerialai.first_experiment import (
    APPROVAL_PHRASE, RESERVE_USD, proposal, validate_approval,
)


class FirstExperimentTests(unittest.TestCase):
    def test_plan_is_bounded_and_not_automatic(self):
        p = proposal()
        self.assertEqual(p["device"], "CPU only")
        self.assertEqual(p["max_containers"], 1)
        self.assertTrue(p["requires_owner_approval"])
        self.assertTrue(p["no_automatic_execution"])
        self.assertTrue(p["estimate_not_hard_cap"])

    def test_explicit_approval_and_budget_required(self):
        for approval, remaining, checked in [
            ("", "30", True),
            (APPROVAL_PHRASE, "30", False),
            (APPROVAL_PHRASE, "0.10", True),
            (APPROVAL_PHRASE, "31", True),
            (APPROVAL_PHRASE, "NaN", True),
            (APPROVAL_PHRASE, "Infinity", True),
        ]:
            with self.subTest(approval=approval, remaining=remaining, checked=checked):
                with self.assertRaises(ValueError):
                    validate_approval(approval, remaining, checked)

    def test_valid_reserve(self):
        self.assertEqual(validate_approval(APPROVAL_PHRASE, "0.25", True), RESERVE_USD)
