"""Smoke-output assertions for generated strict heat/wave corpora."""

from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from gen_data.generate_strict_benchmarks import (
    BoundaryGSpec,
    BoundaryGTerm,
    evaluate_boundary_g,
    forcing_field_from_trace,
    solve_family_trace,
    write_solver_trace_sr,
)
from scripts.verify_strict_smoke import verify_strict_root


def _solver_args(equation: str) -> Namespace:
    return Namespace(
        equation=equation,
        alpha=0.02 if equation == "wave" else 0.01,
        beta=-0.03 if equation == "wave" else 0.03,
        gamma=0.04 if equation == "wave" else 0.02,
        s_left=1.0,
        s_right=1.0,
        lambda_left=1.0,
        lambda_right=1.0,
    )


class StrictSmokeOutputTests(unittest.TestCase):
    def test_solver_trace_recovers_heat_and_wave_forcing_without_grid_time_diffs(self) -> None:
        xs = np.linspace(0.0, 1.0, 21)
        initial_u = np.sin(np.pi * xs)
        f_values = np.cos(np.pi * xs) + 0.5 * np.sin(2.0 * np.pi * xs)
        for equation in ("heat", "wave"):
            args = _solver_args(equation)
            trace = solve_family_trace(
                equation,
                xs=xs,
                snapshot_dt=0.01,
                t_end=0.03,
                dt_solve=0.001,
                initial_u=initial_u,
                f_values=f_values,
                args=args,
                g=0.0,
            )
            _, f_field = forcing_field_from_trace(trace, args)
            recovered = f_field.mean(axis=0)
            self.assertLess(float(np.max(np.abs(recovered - f_values[1:-1]))), 1e-10)
            self.assertEqual(trace.time_derivative_name, "u_tt" if equation == "wave" else "u_t")

    def test_time_dependent_robin_g_is_applied_at_solver_times(self) -> None:
        xs = np.linspace(0.0, 1.0, 21)
        f_values = np.zeros_like(xs)
        g_spec = BoundaryGSpec(
            mode="time_fourier",
            initial=0.25,
            expression="0.25 + 0.2 * sin(pi * t) - 0.1 * (cos(2 * pi * t) - 1)",
            terms=(
                BoundaryGTerm(harmonic=1, sin=0.2, cos_minus_one=0.0),
                BoundaryGTerm(harmonic=2, sin=0.0, cos_minus_one=-0.1),
            ),
        )
        for equation in ("heat", "wave"):
            args = _solver_args(equation)
            trace = solve_family_trace(
                equation,
                xs=xs,
                snapshot_dt=0.01,
                t_end=0.04,
                dt_solve=0.001,
                initial_u=np.zeros_like(xs),
                f_values=f_values,
                args=args,
                g=g_spec.initial,
                boundary_g_spec=g_spec,
            )
            target = np.asarray(evaluate_boundary_g(g_spec, trace.ts), dtype=float)
            self.assertGreater(float(np.ptp(target)), 1e-3)
            self.assertLess(float(np.max(np.abs(trace.g_left - target))), 1e-10)
            self.assertLess(float(np.max(np.abs(trace.g_right - target))), 1e-10)

    def test_write_solver_trace_sr_marks_derivative_source(self) -> None:
        xs = np.linspace(0.0, 1.0, 11)
        args = _solver_args("heat")
        f_values = np.sin(np.pi * xs)
        trace = solve_family_trace(
            "heat",
            xs=xs,
            snapshot_dt=0.01,
            t_end=0.02,
            dt_solve=0.001,
            initial_u=np.zeros_like(xs),
            f_values=f_values,
            args=args,
            g=0.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "heat"
            write_solver_trace_sr(
                data_root=root,
                problem="HBENCH_TRACE_001",
                trace=trace,
                args=args,
                f_values=f_values,
                n_id=2,
                g=0.0,
            )
            boundary = json.loads(
                (root / "sr" / "HBENCH_TRACE_001" / "HBENCH_TRACE_001_boundary.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(boundary["derivative_source"], "solver_trace")
            train = root / "sr" / "HBENCH_TRACE_001" / "HBENCH_TRACE_001_train.csv"
            self.assertIn("x0_t", train.read_text(encoding="utf-8"))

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
                "derivative_source": "solver_trace",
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
            boundary = {
                "problem": problem,
                "derivative_source": "solver_trace",
                "time_derivative": "u_tt",
                "in_distribution": {"derivative_source": "solver_trace"},
                "out_of_distribution": {"derivative_source": "solver_trace"},
            }
            (root / "sr" / problem / f"{problem}_boundary.json").write_text(json.dumps(boundary), encoding="utf-8")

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

    def test_verify_strict_root_accepts_generator_nested_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "heat"
            problem = "HBENCH_STRICT_SMOKE_001"
            (root / "json").mkdir(parents=True)
            (root / "2D").mkdir()
            (root / "2D" / f"{problem}.csv").write_text("t/x,0.0\n0.0,1.0\n", encoding="utf-8")
            (root / "2D" / f"{problem}_ood.csv").write_text("t/x,0.0\n0.0,1.0\n", encoding="utf-8")
            meta = {
                "name": problem,
                "category": "Diffusion / Heat Equation",
                "generation": {
                    "equation_kind": "heat",
                    "original_f_expr": "sin(pi*x)",
                    "f_scale": 4.0,
                    "scaled_f_expr": "(4)*(sin(pi*x))",
                    "effect_metrics": {
                        "effect_rel_id": 0.31,
                        "effect_rel_ood": 0.32,
                        "effect_rel_late_ood": 0.26,
                        "effect_final_rel_id": 0.3,
                        "effect_final_rel_ood": 0.4,
                        "effect_corr_id": 0.5,
                        "effect_corr_ood": 0.6,
                    },
                    "numerical_diagnostics": {"finite_solution": True},
                },
            }
            (root / "json" / f"{problem}.json").write_text(json.dumps(meta), encoding="utf-8")
            summary = {
                "equation_kind": "heat",
                "accepted_count": 1,
                "accepted": [
                    {
                        "name": problem,
                        "f_scale": 4.0,
                        "effect_rel_id": 0.31,
                        "effect_rel_ood": 0.32,
                        "effect_rel_late_ood": 0.26,
                    }
                ],
                "effect_gate_verified": 1,
                "data_root": str(root),
            }
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            report = verify_strict_root(root, equation="heat", min_accepted=1, require_preprocess=False)
            self.assertEqual(report["accepted_count"], 1)

    def test_verify_strict_root_locks_time_fourier_boundary_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "heat"
            problem = "HSTRICTV3DGT_SCHEMA_001"
            expr = "0.25 + 0.2 * sin(1 * pi * t)"
            boundary_g = {
                "schema_version": 1,
                "mode": "time_fourier",
                "canonical_path": "generation.boundary_g",
                "legacy_scalar_role": (
                    "parameters.g_left/g_right are initial-value compatibility aliases, "
                    "not authoritative for time-dependent mode"
                ),
                "initial": 0.25,
                "expression": expr,
                "terms": [{"harmonic": 1, "sin": 0.2, "cos_minus_one": 0.0}],
                "left": "same_as_expression",
                "right": "same_as_expression",
            }
            (root / "json").mkdir(parents=True)
            (root / "2D").mkdir()
            sr_dir = root / "sr" / problem
            sr_dir.mkdir(parents=True)
            (root / "2D" / f"{problem}.csv").write_text("t/x,0.0\n0.0,1.0\n", encoding="utf-8")
            (root / "2D" / f"{problem}_ood.csv").write_text("t/x,0.0\n0.0,1.0\n", encoding="utf-8")
            for split in ("train", "test_id", "test_ood"):
                (sr_dir / f"{problem}_{split}.csv").write_text("t,x0,x1,x0_t,x1_t\n", encoding="utf-8")
            meta = {
                "name": problem,
                "category": "Diffusion / Heat Equation",
                "parameters": {
                    "g_left": 0.25,
                    "g_right": 0.25,
                    "g_left_initial": 0.25,
                    "g_right_initial": 0.25,
                    "boundary_g_mode": "time_fourier",
                },
                "g": {
                    "g_left": {"python": expr},
                    "g_right": {"python": expr},
                },
                "generation": {
                    "equation_kind": "heat",
                    "original_f_expr": "sin(pi*x)",
                    "f_scale": 4.0,
                    "scaled_f_expr": "(4)*(sin(pi*x))",
                    "derivative_source": "solver_trace",
                    "boundary_g": boundary_g,
                    "effect_metrics": {
                        "effect_rel_id": 0.31,
                        "effect_rel_ood": 0.32,
                        "effect_rel_late_ood": 0.26,
                        "effect_final_rel_id": 0.3,
                        "effect_final_rel_ood": 0.4,
                        "effect_corr_id": 0.5,
                        "effect_corr_ood": 0.6,
                    },
                    "numerical_diagnostics": {"finite_solution": True},
                },
            }
            (root / "json" / f"{problem}.json").write_text(json.dumps(meta), encoding="utf-8")
            summary = {
                "equation_kind": "heat",
                "strict_version": "strict_v3_diverse",
                "accepted_count": 1,
                "accepted": [
                    {
                        "name": problem,
                        "f_scale": 4.0,
                        "effect_rel_id": 0.31,
                        "effect_rel_ood": 0.32,
                        "effect_rel_late_ood": 0.26,
                    }
                ],
                "effect_gate_verified": True,
                "data_root": str(root),
                "boundary_g_mode": "time_fourier",
            }
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            boundary = {
                "problem": problem,
                "derivative_source": "solver_trace",
                "time_derivative": "u_t",
                "g": boundary_g,
                "g_gt_left": None,
                "g_gt_right": None,
                "g_left_expression": expr,
                "g_right_expression": expr,
                "in_distribution": {"derivative_source": "solver_trace"},
                "out_of_distribution": {"derivative_source": "solver_trace"},
            }
            (sr_dir / f"{problem}_boundary.json").write_text(json.dumps(boundary), encoding="utf-8")

            report = verify_strict_root(
                root,
                equation="heat",
                min_accepted=1,
                strict_version="strict_v3_diverse",
                require_preprocess=True,
            )
            self.assertEqual(report["accepted_count"], 1)


if __name__ == "__main__":
    unittest.main()
