"""RHS-call sidecar loader for strict_v3 LLM/SR experiments.

The sidecars under ``results/derivative_traces`` store solver RHS-call
derivative arrays.  This adapter converts those arrays back into the SR
dataframe contract used by the existing iterative runner:

``x0_t`` is the recovered forcing target ``f(x)`` and ``x1_t`` is the Robin
boundary target ``g``.  The names are retained for compatibility with the
existing DoLQ-style two-output symbolic-regression code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STRICT_V2_DIR = PROJECT_ROOT / "experiments" / "02_strict_v2_llm_method_validation"
if str(STRICT_V2_DIR) not in sys.path:
    sys.path.insert(0, str(STRICT_V2_DIR))

import strict_v2_adapter as adapter

SOURCE_CONTRACT = "rhs_call_trace_only"
DEFAULT_SIDECAR_ROOT = (
    adapter.PROJECT_ROOT
    / "results"
    / "derivative_traces"
    / "strict_v3_diverse_300x2"
)
FIELDS = ["t", "x0", "x1", "x0_t", "x1_t"]


def _as_path(path: str | Path | None, default: Path) -> Path:
    if path is None:
        return default.resolve()
    p = Path(path)
    return p if p.is_absolute() else (adapter.PROJECT_ROOT / p).resolve()


def _scalar(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.size == 1:
            return value.reshape(()).item()
    return value


def _subsample_indices(length: int, n: int) -> np.ndarray:
    if length <= 0:
        raise ValueError("cannot subsample an empty RHS-call series")
    if n <= 0:
        return np.asarray([], dtype=int)
    if length <= n:
        return np.minimum(np.arange(n), length - 1)
    return np.asarray([min(int(k * length / n), length - 1) for k in range(n)], dtype=int)


def sidecar_path(
    problem: str,
    *,
    sidecar_root: str | Path | None = None,
    root: str | Path | None = None,
    equation: str | None = None,
) -> Path:
    """Resolve the RHS-call sidecar path for a strict_v3 problem."""

    sidecar_base = _as_path(sidecar_root, DEFAULT_SIDECAR_ROOT)
    family = equation or adapter.family_for_problem(problem, root)
    path = sidecar_base / family / f"{problem}_rhs_calls.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing RHS-call sidecar for {problem}: {path}")
    return path


def _load_meta(problem: str, root: str | Path | None) -> dict[str, Any]:
    return adapter.load_problem_meta(problem, root=root)


def _equation_kind(problem: str, root: str | Path | None, z: Any) -> str:
    if "equation_kind" in z.files:
        return str(_scalar(z["equation_kind"]))
    return adapter.equation_kind(_load_meta(problem, root))


def _params(problem: str, root: str | Path | None, z: Any) -> dict[str, float | str]:
    meta_params = adapter.pde_params_from_meta(_load_meta(problem, root))
    out: dict[str, float | str] = dict(meta_params)
    for key in ("alpha", "beta", "gamma"):
        if key in z.files:
            out[key] = float(_scalar(z[key]))
    return out


def _time_mask(t_rhs: np.ndarray, problem: str, root: str | Path | None, split: str) -> np.ndarray:
    if split == "ood":
        return np.ones_like(t_rhs, dtype=bool)
    if split != "id":
        raise ValueError(f"unknown sidecar split: {split!r}")
    meta = _load_meta(problem, root)
    td = meta.get("time_domain") or {}
    t_end = float(td.get("t_end", td.get("t_ood_end", float(t_rhs[-1]) if t_rhs.size else 0.0)))
    # RHS calls at exactly t_end advance into the next interval; keep the ID
    # side aligned to RHS evaluations strictly before the ID horizon.
    return t_rhs < (t_end - 1.0e-12)


def _recover_f_field(z: Any, *, problem: str, root: str | Path | None) -> tuple[np.ndarray, str, dict[str, float | str]]:
    params = _params(problem, root, z)
    equation = _equation_kind(problem, root, z)
    derivative_key = "ut_rhs" if equation == "heat" else "utt_rhs"
    if derivative_key not in z.files:
        raise KeyError(f"{problem}: sidecar lacks required derivative array {derivative_key!r}")
    gamma = float(params["gamma"])
    if abs(gamma) <= 1.0e-15:
        raise ValueError(f"{problem}: gamma must be non-zero to recover forcing")
    field = (
        z[derivative_key]
        - float(params["alpha"]) * z["uxx_rhs"]
        - float(params["beta"]) * z["u_rhs"]
    ) / gamma
    return field, derivative_key, params


def _rows_for_split(
    z: Any,
    *,
    problem: str,
    root: str | Path | None,
    split: str,
) -> pd.DataFrame:
    x = np.asarray(z["x"], dtype=float)
    t_rhs = np.asarray(z["t_rhs"], dtype=float)
    mask = _time_mask(t_rhs, problem, root, split)
    if not np.any(mask):
        raise ValueError(f"{problem}: sidecar split {split!r} has no RHS rows")
    f_field, _, _ = _recover_f_field(z, problem=problem, root=root)
    f_points = np.asarray(f_field[mask, 1:-1], dtype=float).mean(axis=0)
    g_series = 0.5 * (np.asarray(z["g_left_rhs"], dtype=float)[mask] + np.asarray(z["g_right_rhs"], dtype=float)[mask])
    t_series = t_rhs[mask]
    g_indices = _subsample_indices(len(g_series), len(f_points))
    rows = [
        {
            "t": float(t_series[g_idx]),
            "x0": float(x0),
            "x1": float(t_series[g_idx]),
            "x0_t": float(f_target),
            "x1_t": float(g_series[g_idx]),
        }
        for x0, f_target, g_idx in zip(x[1:-1], f_points, g_indices)
    ]
    return pd.DataFrame(rows, columns=FIELDS)


def sidecar_diagnostics(
    problem: str,
    *,
    sidecar_root: str | Path | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Return numeric contract diagnostics for a sidecar-derived SR target."""

    path = sidecar_path(problem, sidecar_root=sidecar_root, root=root)
    with np.load(path, allow_pickle=False) as z:
        contract = str(_scalar(z["source_contract"])) if "source_contract" in z.files else ""
        if contract != SOURCE_CONTRACT:
            raise ValueError(f"{problem}: source_contract={contract!r}, expected {SOURCE_CONTRACT!r}")
        equation = _equation_kind(problem, root, z)
        f_field, derivative_key, _ = _recover_f_field(z, problem=problem, root=root)
        f_values = np.asarray(z["f_values"], dtype=float)
        residual = f_field - f_values[None, :]
        t_rhs = np.asarray(z["t_rhs"], dtype=float)
        id_mask = _time_mask(t_rhs, problem, root, "id")
        train = _rows_for_split(z, problem=problem, root=root, split="id")
        ood = _rows_for_split(z, problem=problem, root=root, split="ood")
        return {
            "problem": problem,
            "equation_kind": equation,
            "sidecar_path": str(path),
            "source_contract": contract,
            "derivative_key": derivative_key,
            "n_rhs_total": int(t_rhs.size),
            "n_rhs_id": int(np.count_nonzero(id_mask)),
            "nx": int(np.asarray(z["x"]).size),
            "n_rows_train": int(len(train)),
            "n_rows_test_id": int(len(train)),
            "n_rows_test_ood": int(len(ood)),
            "max_rhs_identity_error_from_npz": float(_scalar(z["max_rhs_identity_error"])) if "max_rhs_identity_error" in z.files else None,
            "max_recovered_f_vs_f_values": float(np.max(np.abs(residual))) if residual.size else 0.0,
            "mean_abs_recovered_f_vs_f_values": float(np.mean(np.abs(residual))) if residual.size else 0.0,
            "g_left_mean_id": float(np.mean(np.asarray(z["g_left_rhs"], dtype=float)[id_mask])),
            "g_right_mean_id": float(np.mean(np.asarray(z["g_right_rhs"], dtype=float)[id_mask])),
            "g_mean_id": float(
                0.5
                * (
                    np.mean(np.asarray(z["g_left_rhs"], dtype=float)[id_mask])
                    + np.mean(np.asarray(z["g_right_rhs"], dtype=float)[id_mask])
                )
            ),
        }


def validate_sidecar_contract(
    problem: str,
    root: str | Path | None = None,
    *,
    sidecar_root: str | Path | None = None,
) -> dict[str, Any]:
    diag = sidecar_diagnostics(problem, sidecar_root=sidecar_root, root=root)
    if diag["max_recovered_f_vs_f_values"] > 1.0e-9:
        raise ValueError(f"{problem}: sidecar forcing identity mismatch: {diag}")
    return diag


def load_dataframes(
    problem: str,
    dim: int = 2,
    *,
    sidecar_root: str | Path | None = None,
    root: str | Path | None = None,
    diagnostics_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load sidecar-derived train/test dataframes in the existing SR contract."""

    if dim != 2:
        raise ValueError(f"strict_v3 sidecar loader expects dim=2, got {dim}")
    path = sidecar_path(problem, sidecar_root=sidecar_root, root=root)
    with np.load(path, allow_pickle=False) as z:
        contract = str(_scalar(z["source_contract"])) if "source_contract" in z.files else ""
        if contract != SOURCE_CONTRACT:
            raise ValueError(f"{problem}: source_contract={contract!r}, expected {SOURCE_CONTRACT!r}")
        train = _rows_for_split(z, problem=problem, root=root, split="id")
        test_ood = _rows_for_split(z, problem=problem, root=root, split="ood")
    if diagnostics_dir is not None:
        out_dir = Path(diagnostics_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        diag = sidecar_diagnostics(problem, sidecar_root=sidecar_root, root=root)
        (out_dir / f"{problem}.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    return train, train.copy(), test_ood
