"""Smoke runner for the joint_forward fitter on ID_01.

This is intentionally LLM-free: it supplies the known Fourier basis family and
checks whether the evaluator can fit recovered scalars plus the identifiable
source h(x)=gamma*f(x). It is a baseline sanity check, not a benchmark claim.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdesr.data_loader import load_raw_grids  # noqa: E402
from pdesr.evolution import evolution_chain  # noqa: E402
from pdesr.pde_solver import JointForwardFitter  # noqa: E402


def id01_fourier_basis(xs, _x1, params):
    p = np.asarray(params, dtype=float)
    return (
        p[0] * np.sin(np.pi * xs)
        + p[1] * np.cos(np.pi * xs)
        + p[2] * np.sin(2 * np.pi * xs)
        + p[3] * np.cos(2 * np.pi * xs)
        + p[4] * np.sin(3 * np.pi * xs)
        + p[5] * np.cos(3 * np.pi * xs)
        + p[6] * np.sin(4 * np.pi * xs)
        + p[7] * np.cos(4 * np.pi * xs)
    )


def _nmse(pred, true):
    denom = float(np.sum(np.asarray(true) ** 2))
    if denom == 0.0:
        return None
    return float(np.sum((np.asarray(pred) - np.asarray(true)) ** 2) / denom)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", default="ID_01")
    parser.add_argument("--output", default="docs/experiments/reports/joint_forward_smoke.json")
    parser.add_argument("--maxiter", type=int, default=20)
    args = parser.parse_args()

    raw = load_raw_grids(args.problem)
    pde_params = evolution_chain._load_pde_params(args.problem)
    fitter = JointForwardFitter(
        raw,
        {"equation_kind": "heat", "s": pde_params.get("s", 1.0)},
        {"dt_solve": 1e-3, "joint_maxiter": args.maxiter},
    )
    result = fitter.fit_and_score(id01_fourier_basis, 8)
    joint = result["joint_params"]

    xs = raw["in_dist"][1]
    true_f_coeffs = np.array([0.6, 1.4, 1.4, -0.2, -0.9, 2.5, -1.2, -0.7])
    true_h = float(pde_params["gamma"]) * id01_fourier_basis(xs, None, true_f_coeffs)
    pred_h = id01_fourier_basis(xs, None, np.asarray(joint["eta"], dtype=float))

    report = {
        "problem": args.problem,
        "source_mode": joint["source_mode"],
        "source_h_nmse": _nmse(pred_h, true_h),
        "scores": result["scores"],
        "joint_params": joint,
        "truth": {
            "alpha": pde_params.get("alpha"),
            "beta": pde_params.get("beta"),
            "lambda": pde_params.get("lam"),
            "gamma_f_source_only": True,
        },
    }
    out = REPO_ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
