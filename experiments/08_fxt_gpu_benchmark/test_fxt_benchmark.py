from __future__ import annotations

import unittest

from fxt_benchmark import make_demo_dataset, run_benchmark


class FxtBenchmarkTests(unittest.TestCase):
    def test_demo_oracle_derivatives_recover_scalars_and_q(self) -> None:
        report = run_benchmark(make_demo_dataset(nt=21, nx=25), backend="numpy")
        oracle = next(arm for arm in report["arms"] if arm["derivative_source"] == "oracle")
        self.assertLess(oracle["metrics"]["alpha_abs_error"], 1.0e-10)
        self.assertLess(oracle["metrics"]["beta_abs_error"], 1.0e-10)
        self.assertLess(oracle["metrics"]["lambda_abs_error"], 1.0e-10)
        self.assertLess(oracle["metrics"]["q_nmse"], 1.0e-20)

    def test_raw_fd_arm_reports_q_nmse(self) -> None:
        report = run_benchmark(make_demo_dataset(nt=31, nx=35), backend="numpy")
        raw = next(arm for arm in report["arms"] if arm["derivative_source"] == "raw_fd")
        self.assertIn("q_nmse", raw["metrics"])
        self.assertGreaterEqual(raw["metrics"]["q_nmse"], 0.0)
        self.assertEqual(raw["identifiability"]["primary_source"], "q(t,x)=gamma*f(t,x)")


if __name__ == "__main__":
    unittest.main()
