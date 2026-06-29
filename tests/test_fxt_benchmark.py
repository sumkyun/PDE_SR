from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "08_fxt_gpu_benchmark"
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import fxt_benchmark as fxt  # noqa: E402


def test_generated_cases_have_time_dependent_q_and_exclude_fx_benchmarks():
    cases = fxt.default_cases(nt=17, nx=19)

    assert len(cases) >= 2
    for case in cases:
        assert case.u.shape == (17, 19)
        assert case.q.shape == case.u.shape
        assert case.metadata["does_not_use_existing_benchmarks"] is True
        assert "ID_01" in case.metadata["excluded_benchmarks"]
        assert "experiments/06_large_pde" in case.metadata["excluded_benchmarks"]
        assert float(np.var(case.q, axis=0).mean()) > 1e-6
        left = case.u_x[:, 0] + case.lam * case.u[:, 0]
        right = case.u_x[:, -1] + case.lam * case.u[:, -1]
        assert float(np.max(np.abs(left - right))) < 1e-10


def test_synthetic_oracle_fit_recovers_q_primary_and_unknown_parameters():
    case = fxt.default_cases(nt=31, nx=35)[0]

    result = fxt.fit_case(case, "oracle", ridge_q=1e-7, prefer_device="cpu")

    assert np.isfinite(result.q_nmse)
    assert result.pde_residual_rmse < 1e-5
    assert result.boundary_residual_rmse < 1e-10
    assert result.lambda_abs_error < 1e-10
    assert result.n_q_basis > 0
    assert result.used_cuda is False


def test_synthetic_raw_fd_fit_is_finite_and_scores_q_primary():
    case = fxt.default_cases(nt=35, nx=41)[1]

    result = fxt.fit_case(case, "raw_fd", ridge_q=1e-6, prefer_device="cpu")
    lam, boundary_rmse = fxt.estimate_lambda(case, "raw_fd")

    assert np.isfinite(result.q_nmse)
    assert result.pde_residual_rmse < 1e-4
    assert result.n_q_basis > 0
    assert np.isfinite(lam)
    assert boundary_rmse < 5e-2


def test_dataset_fitter_oracle_arm_reports_q_primary_contract():
    report = fxt.run_benchmark(fxt.make_demo_dataset(nt=21, nx=25), backend="numpy")
    oracle = next(arm for arm in report["arms"] if arm["derivative_source"] == "oracle")

    assert oracle["metrics"]["alpha_abs_error"] < 1.0e-10
    assert oracle["metrics"]["beta_abs_error"] < 1.0e-10
    assert oracle["metrics"]["lambda_abs_error"] is None
    assert oracle["metrics"]["q_nmse"] < 1.0e-20
    assert oracle["identifiability"]["primary_source"] == "q(t,x)=gamma*f(t,x)"


def test_smoke_runner_writes_report_with_q_policy(tmp_path):
    out = tmp_path / "smoke.json"
    dataset_dir = tmp_path / "datasets"

    proc = subprocess.run(
        [
            sys.executable,
            str(EXP / "run_smoke.py"),
            "--output",
            str(out),
            "--dataset-dir",
            str(dataset_dir),
            "--nt",
            "17",
            "--nx",
            "19",
            "--device",
            "cpu",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )

    assert "q(t,x)=gamma*f(t,x)" in proc.stdout
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["primary_target"] == "q(t,x)=gamma*f(t,x)"
    assert report["device_summary"]["cuda_used"] is False
    assert report["does_not_use_existing_benchmarks"] is True
    assert len(report["dataset_artifacts"]) >= 4
