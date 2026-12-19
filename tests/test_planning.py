import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from openaerialai.budget import Estimate
from openaerialai.planning import build_plan

ROOT = Path(__file__).resolve().parents[1]


class PlanningTests(unittest.TestCase):
    def test_rate_and_reserve(self):
        estimate = Estimate("L4", Decimal("0.5"), Decimal("2"), Decimal("16"))
        self.assertEqual(estimate.hourly_usd, Decimal("0.963792"))
        self.assertGreater(estimate.reserved_usd, estimate.estimated_usd)

    def test_default_plan_is_never_executable(self):
        result = build_plan(ROOT / "configs/experiment.toml", ROOT / "data/sources.json")
        self.assertFalse(result["execution_enabled"])
        self.assertTrue(result["requires_explicit_owner_approval"])
        self.assertTrue(result["unreviewed_sources"])
        self.assertTrue(result["fits_planning_budget"])

    def test_config_cannot_enable_execution(self):
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "experiment.toml"
            orig = (ROOT / "configs/experiment.toml").read_text(encoding="utf-8")
            cfg.write_text(orig.replace("enabled = false", "enabled = true"), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_plan(cfg, ROOT / "data/sources.json")
