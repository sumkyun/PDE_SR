"""Regression tests for strict_v3 RHS-call sidecar dataframe loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.experiment_imports import strict_v3

sidecar = strict_v3.rhs_sidecar_adapter


ROOT = Path("data/benchmarks/strict_v3_diverse_300x2")
SIDECAR_ROOT = Path("results/derivative_traces/strict_v3_diverse_300x2")
HEAT_PROBLEM = "HSTRICTV3D_GSTEPSMIX_0071"


def _require_sidecars() -> None:
    if not ROOT.exists() or not SIDECAR_ROOT.exists():
        pytest.skip("strict_v3 benchmark or RHS sidecar root not present")


def test_heat_sidecar_loads_existing_sr_contract(tmp_path: Path) -> None:
    _require_sidecars()
    train, test_id, test_ood = sidecar.load_dataframes(
        HEAT_PROBLEM,
        root=ROOT,
        sidecar_root=SIDECAR_ROOT,
        diagnostics_dir=tmp_path,
    )

    assert list(train.columns) == ["t", "x0", "x1", "x0_t", "x1_t"]
    assert list(test_id.columns) == list(train.columns)
    assert list(test_ood.columns) == list(train.columns)
    assert len(train) == 99
    assert len(test_id) == 99
    assert len(test_ood) == 99
    assert np.all(np.isfinite(train.to_numpy(dtype=float)))
    assert (tmp_path / f"{HEAT_PROBLEM}.json").exists()


def test_heat_sidecar_forcing_identity_matches_saved_values() -> None:
    _require_sidecars()
    diag = sidecar.validate_sidecar_contract(
        HEAT_PROBLEM,
        root=ROOT,
        sidecar_root=SIDECAR_ROOT,
    )

    assert diag["source_contract"] == sidecar.SOURCE_CONTRACT
    assert diag["equation_kind"] == "heat"
    assert diag["derivative_key"] == "ut_rhs"
    assert diag["n_rhs_total"] == 10000
    assert diag["n_rhs_id"] == 1000
    assert diag["max_rhs_identity_error_from_npz"] == 0.0
    assert diag["max_recovered_f_vs_f_values"] < 1.0e-9


def test_wave_sidecar_contract_is_supported_without_running_llm() -> None:
    _require_sidecars()
    wave_files = sorted((SIDECAR_ROOT / "wave").glob("*_rhs_calls.npz"))
    if not wave_files:
        pytest.skip("wave sidecars not present")
    problem = wave_files[0].name.removesuffix("_rhs_calls.npz")

    diag = sidecar.validate_sidecar_contract(problem, root=ROOT, sidecar_root=SIDECAR_ROOT)

    assert diag["equation_kind"] == "wave"
    assert diag["derivative_key"] == "utt_rhs"
    assert diag["max_recovered_f_vs_f_values"] < 1.0e-9
