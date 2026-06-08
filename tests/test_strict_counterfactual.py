"""Tests for strict meaningful-forcing counterfactual helpers.

These tests intentionally use stdlib unittest so the repository does not need a
new test dependency.  They define the shared helper contract expected by the
strict heat/wave generator planned in .omx/plans/.
"""

from __future__ import annotations

import math
import unittest
from typing import Any

try:
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover - environment gate
    np = None  # type: ignore[assignment]
    _IMPORT_ERROR: Exception | None = exc
else:
    try:
        from gen_data.strict_counterfactual import (
            EffectGateResult,
            build_accepted_metadata,
            build_rejected_metadata,
            effect_corr,
            effect_final_rel,
            effect_rel,
            effect_rel_late_ood,
            evaluate_effect_gates,
            parse_f_scale_schedule,
            scaled_expression,
        )
    except ModuleNotFoundError as exc:  # pragma: no cover - integration gate
        _IMPORT_ERROR = exc
    else:
        _IMPORT_ERROR = None


_STRICT_HELPER_AVAILABLE = _IMPORT_ERROR is None
_SKIP_REASON = f"strict counterfactual helper unavailable: {_IMPORT_ERROR}"


@unittest.skipUnless(_STRICT_HELPER_AVAILABLE, _SKIP_REASON)
class EffectMetricTests(unittest.TestCase):
    def test_effect_rel_identity_is_zero(self) -> None:
        u = np.array([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(effect_rel(u, u), 0.0)

    def test_effect_rel_nonzero_against_zero_is_one(self) -> None:
        u = np.array([[1.0, -2.0], [3.0, -4.0]])
        self.assertAlmostEqual(effect_rel(u, np.zeros_like(u)), 1.0)

    def test_effect_rel_zero_denominator_is_finite_zero(self) -> None:
        value = effect_rel(np.zeros((2, 2)), np.zeros((2, 2)))
        self.assertTrue(math.isfinite(value))
        self.assertEqual(value, 0.0)

    def test_effect_rel_rejects_nonfinite_inputs(self) -> None:
        self.assertFalse(math.isfinite(effect_rel(np.array([np.nan]), np.array([0.0]))))
        self.assertFalse(math.isfinite(effect_rel(np.array([np.inf]), np.array([0.0]))))

    def test_late_ood_uses_only_late_half(self) -> None:
        forced = np.ones((6, 2))
        zero = np.ones((6, 2))
        # Early half differs a lot, late half is identical.  The late metric must
        # ignore the early discrepancy.
        zero[:3] = 100.0
        self.assertEqual(effect_rel_late_ood(forced, zero), 0.0)
        # When only the late half differs, the metric must see the difference.
        zero = np.ones((6, 2))
        zero[3:] = 0.0
        self.assertAlmostEqual(effect_rel_late_ood(forced, zero), 1.0)

    def test_final_and_correlation_diagnostics_are_finite(self) -> None:
        forced = np.array([[0.0, 1.0], [2.0, 4.0], [3.0, 6.0]])
        zero = np.zeros_like(forced)
        self.assertAlmostEqual(effect_final_rel(forced, zero), 1.0)
        corr = effect_corr(forced, forced * 2.0)
        self.assertTrue(math.isfinite(corr))
        self.assertAlmostEqual(corr, 1.0)


@unittest.skipUnless(_STRICT_HELPER_AVAILABLE, _SKIP_REASON)
class ScaleScheduleTests(unittest.TestCase):
    def test_parse_default_schedule(self) -> None:
        self.assertEqual(parse_f_scale_schedule("1,2,4,8"), [1.0, 2.0, 4.0, 8.0])

    def test_parse_schedule_rejects_invalid_values(self) -> None:
        for text in ("", " ", "1,0,2", "1,-2", "1,nan", "1,inf", "2,1", "1,1,2"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_f_scale_schedule(text)

    def test_scaled_expression_records_whole_expression_scale(self) -> None:
        self.assertEqual(scaled_expression("sin(pi*x)", 1.0), "sin(pi*x)")
        self.assertEqual(scaled_expression("sin(pi*x)", 4.0), "(4.0) * (sin(pi*x))")

    def test_scaling_only_changes_f_metadata_not_pde_or_grid_config(self) -> None:
        base_config: dict[str, Any] = {
            "alpha": 0.01,
            "beta": 0.03,
            "gamma": 0.02,
            "ic_seed": 123,
            "grid": {"nx": 17, "t_end": 0.04},
            "f": {"python": "sin(pi*x)"},
        }
        meta = build_accepted_metadata(
            candidate_id="CAND_001",
            family="heat",
            equation_kind="heat",
            original_f_expr=base_config["f"]["python"],
            f_scale=4.0,
            metrics={
                "effect_rel_id": 0.4,
                "effect_rel_ood": 0.5,
                "effect_rel_late_ood": 0.35,
                "effect_final_rel_id": 0.2,
                "effect_final_rel_ood": 0.3,
                "effect_corr_id": 0.9,
                "effect_corr_ood": 0.8,
            },
            numerical_diagnostics={"finite_solution": True},
            seed_config={k: v for k, v in base_config.items() if k != "f"},
        )
        self.assertEqual(meta["alpha"], base_config["alpha"])
        self.assertEqual(meta["beta"], base_config["beta"])
        self.assertEqual(meta["gamma"], base_config["gamma"])
        self.assertEqual(meta["ic_seed"], base_config["ic_seed"])
        self.assertEqual(meta["grid"], base_config["grid"])
        self.assertEqual(meta["original_f_expr"], "sin(pi*x)")
        self.assertEqual(meta["f_scale"], 4.0)
        self.assertEqual(meta["scaled_f_expr"], "(4.0) * (sin(pi*x))")


@unittest.skipUnless(_STRICT_HELPER_AVAILABLE, _SKIP_REASON)
class GateOrderingTests(unittest.TestCase):
    def test_nonfinite_solution_rejected_before_metrics(self) -> None:
        result = evaluate_effect_gates(
            forced_id=np.array([[np.nan]]),
            zero_id=np.array([[0.0]]),
            forced_ood=np.array([[1.0]]),
            zero_ood=np.array([[0.0]]),
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "nonfinite_solution")
        self.assertEqual(result.metrics, {})

    def test_weak_effect_rejected_after_finite_metrics(self) -> None:
        result = evaluate_effect_gates(
            forced_id=np.ones((4, 2)),
            zero_id=np.ones((4, 2)) * 0.95,
            forced_ood=np.ones((6, 2)),
            zero_ood=np.ones((6, 2)) * 0.95,
            min_effect_rel_id=0.30,
            min_effect_rel_ood=0.30,
            min_effect_rel_late_ood=0.25,
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "effect_rel_id_too_small")
        self.assertIn("effect_rel_id", result.metrics)

    def test_accepts_when_all_strict_gates_pass(self) -> None:
        result = evaluate_effect_gates(
            forced_id=np.ones((4, 2)),
            zero_id=np.zeros((4, 2)),
            forced_ood=np.ones((6, 2)),
            zero_ood=np.zeros((6, 2)),
        )
        self.assertTrue(result.accepted)
        self.assertEqual(result.reason, "accepted")
        self.assertGreaterEqual(result.metrics["effect_rel_id"], 0.30)
        self.assertGreaterEqual(result.metrics["effect_rel_ood"], 0.30)
        self.assertGreaterEqual(result.metrics["effect_rel_late_ood"], 0.25)

    def test_smallest_passing_scale_can_be_selected_by_caller_order(self) -> None:
        schedules = [1.0, 2.0, 4.0, 8.0]
        results: list[tuple[float, EffectGateResult]] = []
        for scale in schedules:
            # scale=1 and 2 are weak; scale=4 is the first passing scale.
            forced = np.ones((4, 2)) * scale
            zero = np.ones((4, 2)) * 3.0
            results.append((scale, evaluate_effect_gates(forced, zero, forced, zero)))
        accepted = [(scale, result) for scale, result in results if result.accepted]
        self.assertTrue(accepted)
        self.assertEqual(accepted[0][0], 4.0)


@unittest.skipUnless(_STRICT_HELPER_AVAILABLE, _SKIP_REASON)
class MetadataSchemaTests(unittest.TestCase):
    REQUIRED_ACCEPTED = {
        "candidate_id",
        "family",
        "equation_kind",
        "original_f_expr",
        "f_scale",
        "scaled_f_expr",
        "effect_rel_id",
        "effect_rel_ood",
        "effect_rel_late_ood",
        "effect_final_rel_id",
        "effect_final_rel_ood",
        "effect_corr_id",
        "effect_corr_ood",
        "numerical_diagnostics",
        "accepted",
    }

    def test_accepted_metadata_schema_has_required_audit_fields(self) -> None:
        meta = build_accepted_metadata(
            candidate_id="CAND_001",
            family="wave",
            equation_kind="wave",
            original_f_expr="cos(pi*x)",
            f_scale=2.0,
            metrics={
                "effect_rel_id": 0.31,
                "effect_rel_ood": 0.32,
                "effect_rel_late_ood": 0.26,
                "effect_final_rel_id": 0.2,
                "effect_final_rel_ood": 0.3,
                "effect_corr_id": 0.1,
                "effect_corr_ood": 0.2,
            },
            numerical_diagnostics={"finite_solution": True, "recovery_rel_id": 0.05},
            seed_config={"seed": 77, "alpha": 0.02, "beta": -0.03, "gamma": 0.04},
        )
        self.assertTrue(self.REQUIRED_ACCEPTED.issubset(meta))
        self.assertTrue(meta["accepted"])
        self.assertEqual(meta["scaled_f_expr"], "(2.0) * (cos(pi*x))")

    def test_rejected_metadata_records_attempts_and_final_reason(self) -> None:
        rejected = build_rejected_metadata(
            candidate_id="CAND_002",
            family="heat",
            equation_kind="heat",
            attempted_scales=[
                {"f_scale": 1.0, "reason": "effect_rel_id_too_small"},
                {"f_scale": 2.0, "reason": "nonfinite_solution"},
            ],
            final_reason="nonfinite_solution",
        )
        self.assertFalse(rejected["accepted"])
        self.assertEqual(rejected["candidate_id"], "CAND_002")
        self.assertEqual(rejected["family"], "heat")
        self.assertEqual(rejected["equation_kind"], "heat")
        self.assertEqual(rejected["final_reason"], "nonfinite_solution")
        self.assertEqual(len(rejected["attempted_scales"]), 2)


if __name__ == "__main__":
    unittest.main()
