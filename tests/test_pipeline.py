"""
Automated Unit & Analytical Integrity Tests for PulseOne Analytics Pipeline.
"""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.ab_testing import apply_cuped, benjamini_hochberg, calculate_required_sample_size, two_proportion_z_test
from src.config import PROCESSED_DATA_DIR, WAREHOUSE_PATH


class TestAnalyticsPrimitives(unittest.TestCase):
    def test_sample_size_calculation(self):
        n = calculate_required_sample_size(baseline_rate=0.20, mde_abs=0.03, alpha=0.05, power=0.80)
        self.assertGreater(n, 2500)
        self.assertLess(n, 3500)

    def test_two_proportion_z_test_detects_clear_lift(self):
        lift, p_val, ci = two_proportion_z_test(200, 1000, 280, 1000)
        self.assertAlmostEqual(lift, 0.08, places=4)
        self.assertLess(p_val, 0.001)
        self.assertGreater(ci[0], 0.04)

    def test_cuped_reduces_variance_when_correlated(self):
        rng = np.random.default_rng(7)
        x = rng.normal(10, 2, size=2000)
        is_treat = rng.integers(0, 2, size=2000)
        y = 0.8 * x + 0.5 * is_treat + rng.normal(0, 0.5, size=2000)
        p_val, var_red_pct, _ = apply_cuped(y, x, is_treat)
        self.assertGreater(var_red_pct, 50.0)
        self.assertLess(p_val, 0.001)

    def test_benjamini_hochberg_monotonicity(self):
        p = np.array([0.001, 0.02, 0.04, 0.50])
        q = benjamini_hochberg(p)
        self.assertTrue(np.all(q >= p))
        self.assertTrue(np.all(np.diff(q) >= 0))

    def test_warehouse_outputs_exist_after_run(self):
        if not WAREHOUSE_PATH.exists():
            self.skipTest("Warehouse not generated yet; run `python main.py` first.")
        users = pd.read_csv(PROCESSED_DATA_DIR / "users_clean.csv")
        sessions = pd.read_csv(PROCESSED_DATA_DIR / "sessions_clean.csv")
        billing = pd.read_csv(PROCESSED_DATA_DIR / "subscriptions_billing_raw.csv") if False else pd.read_csv(PROCESSED_DATA_DIR / "billing_clean.csv")
        self.assertEqual(users["user_id"].duplicated().sum(), 0)
        self.assertTrue((sessions["duration_minutes"] > 0).all())
        self.assertTrue((sessions["duration_minutes"] <= 240.0).all())
        self.assertTrue((billing["subscription_amount_usd"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
