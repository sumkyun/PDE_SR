"""Smoke-output assertions for generated strict heat/wave corpora."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.verify_strict_smoke import verify_strict_root


class StrictSmokeOutputTests(unittest.TestCase):
    def test_verify_strict_root_accepts_expected_minimal_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "wave"
            problem = "WBENCH_STRICT_SMOKE_001"
            (root / "json").mkdir(parents=True)
            (root / "2D").mkdir()
            (root / "sr" / problem).mkdir(parents=True)
            (root / "2D" / f"{problem}.csv").write_text("t/x,0.0\n0.0,1.0\n", encoding="utf-8")
            (root / "2D" / f"{problem}_ood.csv").write_text("t/x,0.0\n0.0,1.0\n", encoding="utf-8")
            (root / "sr" / problem / f"{problem}_train.csv").write_text("t,x0,x1,x0_t,x1_t\n", encoding="utf-8")
            (root / "sr" / problem / f"{problem}_test_id.csv").write_text("t,x0,x1,x0_t,x1_t\n", encoding="utf-8")
            (root / "sr" / problem / f"{problem}_test_ood.csv").write_text("t,x0,x1,x0_t,x1_t\n", encoding="utf-8")
            meta = {
                "name": problem,
                "family": "wave",
                "equation_kind": "wave",
                "original_f_expr": "sin(pi*x)",
                "f_scale": 1.0,
                "scaled_f_expr": "sin(pi*x)",
                "effect_rel_id": 0.31,
                "effect_rel_ood": 0.32,
                "effect_rel_late_ood": 0.26,
                "effect_final_rel_id": 0.3,
                "effect_final_rel_ood": 0.4,
                "effect_corr_id": 0.5,
                "effect_corr_ood": 0.6,
                "numerical_diagnostics": {"finite_solution": True},
            }
            (root / "json" / f"{problem}.json").write_text(json.dumps(meta), encoding="utf-8")
            summary = {
                "equation_kind": "wave",
                "accepted_count": 1,
                "accepted": [meta],
                "rejected_count": 1,
                "rejection_reasons": {"effect_rel_id_too_small": 1},
                "effect_gate_verified": True,
                "no_overwrite_root": str(root),
            }
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            report = verify_strict_root(root, equation="wave", min_accepted=1, require_preprocess=True)
            self.assertEqual(report["accepted_count"], 1)
            self.assertEqual(report["problem_count"], 1)

    def test_verify_strict_root_rejects_missing_effect_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "heat"
            problem = "HBENCH_STRICT_SMOKE_001"
            (root / "json").mkdir(parents=True)
            (root / "2D").mkdir()
            (root / "2D" / f"{problem}.csv").write_text("t/x,0.0\n0.0,1.0\n", encoding="utf-8")
            (root / "2D" / f"{problem}_ood.csv").write_text("t/x,0.0\n0.0,1.0\n", encoding="utf-8")
            meta = {
                "name": problem,
                "family": "heat",
                "equation_kind": "heat",
                "original_f_expr": "sin(pi*x)",
                "f_scale": 1.0,
                "scaled_f_expr": "sin(pi*x)",
                "effect_rel_id": 0.31,
                "effect_rel_ood": 0.32,
                # missing effect_rel_late_ood
                "numerical_diagnostics": {"finite_solution": True},
            }
            (root / "json" / f"{problem}.json").write_text(json.dumps(meta), encoding="utf-8")
            summary = {"equation_kind": "heat", "accepted_count": 1, "accepted": [meta]}
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            with self.assertRaises(AssertionError):
                verify_strict_root(root, equation="heat", min_accepted=1, require_preprocess=False)


if __name__ == "__main__":
    unittest.main()
