from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from fxt_benchmark import default_cases, estimate_lambda, fit_case  # noqa: E402


class FxtBenchmarkTests(unittest.TestCase):
    def test_generated_cases_have_time_dependent_q_and_consistent_boundary(self) -> None:
        cases = default_cases(nt=17, nx=19)
        self.assertGreaterEqual(len(cases), 2)
        for case in cases:
            self.assertEqual(case.u.shape, (17, 19))
            self.assertEqual(case.q.shape, case.u.shape)
            self.assertTrue(case.metadata["does_not_use_existing_benchmarks"])
            self.assertIn("ID_01", case.metadata["excluded_benchmarks"])
            self.assertGreater(float(np.var(case.q, axis=0).mean()), 1e-6)
            left = case.u_x[:, 0] + case.lam * case.u[:, 0]
            right = case.u_x[:, -1] + case.lam * case.u[:, -1]
            self.assertLess(float(np.max(np.abs(left - right))), 1e-10)

    def test_oracle_fit_recovers_primary_q_and_unknown_parameters(self) -> None:
        case = default_cases(nt=31, nx=35)[0]
        result = fit_case(case, "oracle", ridge_q=1e-7, prefer_device="cpu")
        self.assertLess(result.q_nmse, 1e-8)
        self.assertLess(result.alpha_abs_error, 5e-5)
        self.assertLess(result.beta_abs_error, 5e-5)
        self.assertLess(result.lambda_abs_error, 1e-10)
        self.assertFalse(result.used_cuda)

    def test_raw_fd_fit_is_finite_and_scores_q_primary(self) -> None:
        case = default_cases(nt=35, nx=41)[1]
        result = fit_case(case, "raw_fd", ridge_q=1e-6, prefer_device="cpu")
        self.assertTrue(np.isfinite(result.q_nmse))
        self.assertLess(result.q_nmse, 5e-3)
        self.assertLess(result.lambda_abs_error, 5e-3)
        lam, boundary_rmse = estimate_lambda(case, "raw_fd")
        self.assertTrue(np.isfinite(lam))
        self.assertLess(boundary_rmse, 5e-3)

    def test_smoke_runner_writes_report_with_q_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke.json"
            cmd = [
                sys.executable,
                str(EXPERIMENT_DIR / "run_smoke.py"),
                "--output",
                str(out),
                "--dataset-dir",
                str(Path(tmp) / "datasets"),
                "--nt",
                "17",
                "--nx",
                "19",
            ]
            proc = subprocess.run(cmd, check=True, text=True, capture_output=True)
            self.assertIn("q(t,x)=gamma*f(t,x)", proc.stdout)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["primary_target"], "q(t,x)=gamma*f(t,x)")
            self.assertFalse(report["device_summary"]["cuda_used"])
            self.assertTrue(report["does_not_use_existing_benchmarks"])
            self.assertGreaterEqual(len(report["dataset_artifacts"]), 4)


if __name__ == "__main__":
    unittest.main()
