import math
import unittest

import numpy as np

from gen_data.strict_counterfactual import (
    EffectThresholds,
    assess_effect_gates,
    choose_smallest_passing_scale,
    counterfactual_metrics,
    effect_rel,
    effect_rel_late_ood,
    parse_scale_schedule,
    scale_forcing_values,
    scaled_expression,
)


class StrictCounterfactualTests(unittest.TestCase):
    def test_effect_rel_identity_and_zero_counterfactual(self):
        U = np.array([[1.0, -2.0], [3.0, 4.0]])
        self.assertEqual(effect_rel(U, U), 0.0)
        self.assertAlmostEqual(effect_rel(U, np.zeros_like(U)), 1.0)

    def test_zero_denominator_is_finite(self):
        value = effect_rel(np.zeros((2, 2)), np.zeros((2, 2)))
        self.assertTrue(math.isfinite(value))
        self.assertEqual(value, 0.0)

    def test_late_ood_uses_late_half_after_id_window(self):
        U_f = np.zeros((6, 2))
        U_0 = np.zeros((6, 2))
        U_f[2, :] = 10.0  # early OOD only
        self.assertEqual(effect_rel_late_ood(U_f, U_0, n_id=2), 0.0)
        U_f[5, :] = 2.0  # late OOD
        self.assertGreater(effect_rel_late_ood(U_f, U_0, n_id=2), 0.0)

    def test_counterfactual_metrics_include_required_gates(self):
        U_f = np.ones((6, 3))
        U_0 = np.zeros((6, 3))
        metrics = counterfactual_metrics(U_f, U_0, n_id=3)
        for key in ("effect_rel_id", "effect_rel_ood", "effect_rel_late_ood"):
            self.assertIn(key, metrics)
            self.assertAlmostEqual(metrics[key], 1.0)

    def test_parse_scale_schedule_rejects_unsupported_policies(self):
        self.assertEqual(parse_scale_schedule("1,2,4,8"), [1.0, 2.0, 4.0, 8.0])
        for text in ("", "1,,2", "1,1", "2,1", "1,-2", "1,nan", "1,inf"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_scale_schedule(text)

    def test_scaling_only_changes_forcing_values_and_metadata(self):
        vals = np.array([1.0, -2.0, 3.0])
        scaled = scale_forcing_values(vals, 4.0)
        np.testing.assert_allclose(scaled, np.array([4.0, -8.0, 12.0]))
        np.testing.assert_allclose(vals, np.array([1.0, -2.0, 3.0]))
        self.assertEqual(scaled_expression("sin(pi*x)", 4.0), "(4)*(sin(pi*x))")

    def test_effect_gate_order_and_smallest_passing_scale(self):
        thresholds = EffectThresholds(0.30, 0.30, 0.25)
        ok, reason = assess_effect_gates(
            {"effect_rel_id": 0.40, "effect_rel_ood": 0.40, "effect_rel_late_ood": 0.10},
            thresholds,
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "weak_effect_late_ood")

        def assess(scale):
            accepted = scale >= 4.0
            return {"f_scale": scale, "accepted": accepted, "reason": "accepted" if accepted else "weak_effect_id"}

        accepted, attempts = choose_smallest_passing_scale([1.0, 2.0, 4.0, 8.0], assess)
        self.assertEqual(accepted["f_scale"], 4.0)
        self.assertEqual([a["f_scale"] for a in attempts], [1.0, 2.0, 4.0])


if __name__ == "__main__":
    unittest.main()
