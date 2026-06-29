from __future__ import annotations

import builtins

import numpy as np
import pytest

from pdesr.derivative_source import (
    build_oracle_residual,
    compute_posthoc_derivatives,
    derivative_status,
    normalize_derivative_source,
)


def _heat_grid(nt: int = 101, nx: int = 81):
    ts = np.linspace(0.0, 0.2, nt)
    xs = np.linspace(0.0, 1.0, nx)
    T, X = np.meshgrid(ts, xs, indexing="ij")
    U = np.exp(-T) * np.sin(np.pi * X)
    return ts, xs, U


def test_posthoc_fd_derivatives_only_uses_arrays_without_file_access(monkeypatch):
    ts, xs, U = _heat_grid()

    def forbidden_open(*args, **kwargs):  # pragma: no cover - called only on leakage
        raise AssertionError(f"strict derivative transform opened a file: {args}")

    monkeypatch.setattr(builtins, "open", forbidden_open)
    fields = compute_posthoc_derivatives(ts, xs, U, equation_kind="heat")

    assert fields.derivative_source == "posthoc_fd_derivatives_only"
    assert fields.parameter_source == "none"
    assert fields.time_derivative.shape == (len(ts) - 2, len(xs) - 2)
    assert fields.u_xx.shape == fields.time_derivative.shape


def test_heat_synthetic_derivatives_match_analytic_with_fd_tolerance():
    ts, xs, U = _heat_grid()
    fields = compute_posthoc_derivatives(ts, xs, U, equation_kind="heat")
    T, X = np.meshgrid(fields.interior_ts, fields.interior_xs, indexing="ij")
    true_ut = -np.exp(-T) * np.sin(np.pi * X)
    true_uxx = -(np.pi**2) * np.exp(-T) * np.sin(np.pi * X)

    assert np.max(np.abs(fields.time_derivative - true_ut)) < 2e-5
    assert np.max(np.abs(fields.u_xx - true_uxx)) < 2e-3


def test_oracle_residual_is_separate_and_labeled():
    ts, xs, U = _heat_grid()
    fields = compute_posthoc_derivatives(ts, xs, U, equation_kind="heat")
    result = build_oracle_residual(fields, alpha=0.01, beta=0.03, gamma=0.02, lam=1.0)

    assert result.derivative_source == "posthoc_fd_oracle_residual"
    assert result.parameter_source == "oracle_metadata"
    assert result.provenance["parameter_source"] == "oracle_metadata"
    assert result.f_by_x is not None
    assert result.g_series is not None


def test_smoothed_oracle_residual_emits_finite_provenance_and_status():
    ts, xs, U = _heat_grid()
    rng = np.random.default_rng(7)
    noisy = U + 1e-4 * rng.standard_normal(U.shape)
    raw = build_oracle_residual(
        compute_posthoc_derivatives(ts, xs, noisy, equation_kind="heat"),
        alpha=0.01,
        beta=0.03,
        gamma=0.02,
    )
    smoothed_fields = compute_posthoc_derivatives(
        ts,
        xs,
        noisy,
        equation_kind="heat",
        smoothing={"method": "gaussian", "sigma": 0.75},
    )
    smoothed = build_oracle_residual(smoothed_fields, alpha=0.01, beta=0.03, gamma=0.02)
    status = "improved" if np.var(smoothed.h_grid) <= np.var(raw.h_grid) else "no_improvement"

    assert smoothed.derivative_source == "posthoc_smoothed_fd_oracle_residual"
    assert smoothed.provenance["smoothing_method"] == "gaussian"
    assert smoothed.provenance["smoothing_params"] == {"sigma": 0.75}
    assert status in {"improved", "no_improvement"}
    assert np.all(np.isfinite(smoothed.h_grid))


def test_canonical_enum_mapping():
    assert normalize_derivative_source("sr_csv") == "precomputed_residual_dataset"
    assert normalize_derivative_source("rhs_sidecar") == "trace_rhs_oracle_residual"
    assert normalize_derivative_source("solver_trace") == "trace_rhs_oracle_residual"
    assert normalize_derivative_source("posthoc_fd", "none") == "posthoc_fd_derivatives_only"
    assert normalize_derivative_source("posthoc_fd", "oracle_metadata") == "posthoc_fd_oracle_residual"
    assert normalize_derivative_source("posthoc_smoothed_fd", "oracle_metadata") == "posthoc_smoothed_fd_oracle_residual"


def test_wave_status_thresholds():
    assert derivative_status(0.2, equation_kind="wave", trace_available=True) == "noisy"
    assert derivative_status(None, equation_kind="wave", trace_available=False) == "unverified_wave_second_time_derivative"
    assert derivative_status(0.01, equation_kind="wave", trace_available=True) == "ok"
    assert derivative_status(999.0, equation_kind="heat", trace_available=True) == "ok"


def test_invalid_equation_kind_must_not_be_inferred_from_metadata():
    ts, xs, U = _heat_grid()
    with pytest.raises(ValueError, match="equation_kind"):
        compute_posthoc_derivatives(ts, xs, U, equation_kind="from_dataset_metadata")
