"""Tests for strict_v3 RHS-call derivative sidecar generation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gen_data.generate_strict_v3_rhs_call_sidecars import (
    SOURCE_CONTRACT,
    StrictCase,
    _heat_rhs_call_trace,
    _wave_rhs_call_trace,
    estimate_case_bytes,
    identity_error,
    iter_cases,
    save_case_sidecar,
)


def _case(equation: str) -> StrictCase:
    x = np.linspace(0.0, 1.0, 11)
    return StrictCase(
        equation=equation,
        problem=f"{equation.upper()}_UNIT",
        json_path=Path("unit.json"),
        csv_path=Path("unit.csv"),
        meta={"name": f"{equation.upper()}_UNIT"},
        x=x,
        f_values=np.sin(np.pi * x),
        alpha=0.02 if equation == "wave" else 0.01,
        beta=-0.03 if equation == "wave" else 0.03,
        gamma=0.04 if equation == "wave" else 0.02,
        s_left=1.0,
        s_right=1.0,
        lambda_left=1.0,
        lambda_right=1.0,
        g_left=0.25,
        g_right=0.25,
        ic_seed=1234,
        ic_amp=0.1,
        ic_modes=4,
        initial_velocity=0.0,
        snapshot_dt=0.01,
        dt_solve=0.001,
        t_end=0.02,
        length=1.0,
        original_f_expr="sin(pi*x)",
        f_scale=1.0,
    )


class StrictV3RhsCallSidecarTests(unittest.TestCase):
    def test_heat_trace_records_substeps_and_identity(self) -> None:
        case = _case("heat")
        arrays = _heat_rhs_call_trace(case)
        self.assertEqual(arrays["u_rhs"].shape, (20, 11))
        self.assertEqual(arrays["t_rhs"].shape, (20,))
        self.assertIn("ut_rhs", arrays)
        self.assertLess(identity_error(case, arrays), 1e-12)
        self.assertTrue(np.all(np.isfinite(arrays["ut_rhs"])))

    def test_wave_trace_records_substeps_and_identity(self) -> None:
        case = _case("wave")
        arrays = _wave_rhs_call_trace(case)
        self.assertEqual(arrays["u_rhs"].shape, (20, 11))
        self.assertEqual(arrays["t_rhs"].shape, (20,))
        self.assertIn("utt_rhs", arrays)
        self.assertLess(identity_error(case, arrays), 1e-12)
        self.assertTrue(np.all(np.isfinite(arrays["utt_rhs"])))

    def test_save_sidecar_writes_required_npz_contract(self) -> None:
        case = _case("heat")
        with tempfile.TemporaryDirectory() as tmp:
            result = save_case_sidecar(case, Path(tmp))
            self.assertTrue(result["all_finite"])
            self.assertEqual(result["derivative_key"], "ut_rhs")
            with np.load(result["path"]) as z:
                for key in (
                    "x",
                    "t_rhs",
                    "u_rhs",
                    "uxx_rhs",
                    "ut_rhs",
                    "g_left_rhs",
                    "g_right_rhs",
                    "equation_kind",
                    "problem",
                    "source_contract",
                    "metadata_json",
                ):
                    self.assertIn(key, z.files)
                self.assertEqual(z["source_contract"].item(), SOURCE_CONTRACT)
                self.assertEqual(z["equation_kind"].item(), "heat")
                self.assertEqual(z["u_rhs"].shape, z["uxx_rhs"].shape)
                self.assertEqual(z["u_rhs"].shape, z["ut_rhs"].shape)
                metadata = json.loads(z["metadata_json"].item())
                self.assertEqual(metadata["source_contract"], SOURCE_CONTRACT)

    def test_existing_strict_v3_case_estimate_uses_rhs_rows(self) -> None:
        root = Path("data/benchmarks/strict_v3_diverse_300x2")
        if not root.exists():
            self.skipTest("strict_v3 benchmark root not present")
        case = next(iter_cases(root, ["heat"]))
        self.assertEqual(case.equation, "heat")
        self.assertEqual(case.x.shape[0], 101)
        self.assertGreater(estimate_case_bytes(case), 0)
