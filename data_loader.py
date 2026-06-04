"""
Data loading for the PDE symbolic-regression loop.

Loads the SR-ready datasets produced by ``preprocess_pde.py`` (located under
``data/sr/<problem>/``) and builds a system description for the Sampler prompt.
"""

import json
import os
from typing import Tuple, Dict

import numpy as np
import pandas as pd


def _load_problem_meta(problem_name: str) -> dict:
    meta_path = f"./data/json/{problem_name}.json"
    if not os.path.exists(meta_path):
        return {}
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _equation_kind(meta: dict) -> str:
    category = str(meta.get("category", "")).lower()
    eq = " ".join((meta.get("equation") or {}).get("python", []))
    if "wave" in category or "u_tt" in eq:
        return "wave"
    return "heat"


def load_dataframes(
    problem_name: str,
    dim: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test_id, and test_ood datasets for a problem.

    Args:
        problem_name: Problem name (e.g., "ID_01")
        dim: Dimension (unused for path; kept for signature compatibility)

    Returns:
        Tuple of (df_train, df_test_id, df_test_ood)
    """
    base_path = f"./data/sr/{problem_name}"
    df_train = pd.read_csv(f"{base_path}/{problem_name}_train.csv")
    df_test_id = pd.read_csv(f"{base_path}/{problem_name}_test_id.csv")
    df_test_ood = pd.read_csv(f"{base_path}/{problem_name}_test_ood.csv")
    return df_train, df_test_id, df_test_ood


def create_describe(problem_name: str) -> str:
    """Generate a PDE-aware system description for the Sampler prompt.

    Shows the KNOWN heat equation (with its coefficients) and the KNOWN Robin
    boundary, then asks the LLM to find the forcing f(x0). The boundary constant g
    is fit automatically (a single number) — the LLM does NOT propose g
    (per docs/llm_io.md).

    Args:
        problem_name: Problem name (e.g., "ID_01")

    Returns:
        Formatted description string.

    Raises:
        ValueError: If the metadata JSON is not found.
    """
    meta_path = f"./data/json/{problem_name}.json"
    if not os.path.exists(meta_path):
        raise ValueError(f"Could not find {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    p = meta.get("parameters", {})
    alpha = p.get("alpha")
    beta = p.get("beta")
    gamma = p.get("gamma")
    s = p.get("s_left", 1.0)
    lam = p.get("lambda_left", 1.0)
    lhs = "u_tt" if _equation_kind(meta) == "wave" else "u_t"
    name = "wave equation" if lhs == "u_tt" else "heat equation"

    lines = [
        f"Known 1D {name} (spatial x0 in [0, 1]):",
        f"    {lhs} = {alpha}*u_xx + {beta}*u + {gamma}*f(x0)",
        f"Known Robin boundary at both ends:  {s}*u_x + {lam}*u = g",
        "",
        "Find the forcing f(x0). The boundary constant g is fit automatically (a single",
        "number) — you do NOT propose g.",
    ]
    return "\n".join(lines).strip()


def load_raw_grids(problem_name: str) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load the raw 2D solution grids for a problem (in-distribution and OOD).

    Reads ``data/2D/<problem>.csv`` (in-dist) and ``data/2D/<problem>_ood.csv``
    (ood). Each CSV layout:
      - row 0 (header): first cell ``t/x``, then the x grid (0.00 .. 1.00).
      - col 0: the t labels.
      - cell(i, j): u(t_i, x_j).

    Args:
        problem_name: Problem name (e.g., "ID_01").

    Returns:
        Dict with keys ``"in_dist"`` and ``"ood"``, each mapping to a tuple
        ``(ts, xs, U)`` where:
          - ts: 1D np.ndarray of shape (n_t,)  (time labels from col 0)
          - xs: 1D np.ndarray of shape (n_x,)  (space grid from header)
          - U : 2D np.ndarray of shape (n_t, n_x), U[i, j] = u(t_i, x_j)

    Raises:
        ValueError: If a required CSV file is not found.
    """

    def _read_grid(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not os.path.exists(path):
            raise ValueError(f"Could not find {path}")
        # Standard raw-grid CSV contract: first header cell is "t/x", remaining
        # header cells are x labels; first column contains t labels.
        df = pd.read_csv(path, index_col=0)
        ts = df.index.to_numpy(dtype=float)
        xs = df.columns.to_numpy(dtype=float)
        U = df.to_numpy(dtype=float)
        return ts, xs, U

    base = f"./data/2D/{problem_name}"
    return {
        "in_dist": _read_grid(f"{base}.csv"),
        "ood": _read_grid(f"{base}_ood.csv"),
    }


def create_df_dict(
    df_train: pd.DataFrame,
    df_test_id: pd.DataFrame,
    df_test_ood: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """Create a dictionary of dataframes for scoring."""
    return {
        "train": df_train,
        "test_id": df_test_id,
        "test_ood": df_test_ood,
    }
