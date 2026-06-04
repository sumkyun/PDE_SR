"""
Preprocess raw PDE solution grids u(t, x) into SR-ready datasets.

Governing (heat) equation, with known constants alpha, beta, gamma:

    u_t = alpha * u_xx + beta * u + gamma * f(x)      (heat/diffusion)
    u_tt = alpha * u_xx + beta * u + gamma * f(x)     (wave)

so the forcing term can be recovered pointwise from the data:

    f(x) = ( D_t u - alpha * u_xx - beta * u ) / gamma

where ``D_t u`` is ``u_t`` for heat/diffusion problems and ``u_tt`` for wave
problems.

Robin boundary condition with unknown constant g (both ends):

    s * u_x + lambda * u = g

This script turns the raw grids (data/2D/<P>.csv in-distribution and
data/2D/<P>_ood.csv out-of-distribution) into a 2-equation SR dataset that the
DoLQ-style sampler/optimizer loop can consume directly:

    x0    = spatial coordinate x in [0, 1]      (feature for f)
    x0_t  = recovered forcing f(x)              (target for f)
    x1    = time t                              (dummy feature for g)
    x1_t  = boundary measurement s*u_x + lambda*u  (target, ~ constant g)

Outputs (data/sr/<P>/):
    <P>_train.csv     columns: t, x0, x1, x0_t, x1_t   (from in-distribution)
    <P>_test_id.csv   same as train (in-distribution)
    <P>_test_ood.csv  from out-of-distribution grid (final evaluation only)
    <P>_boundary.json estimated g vs ground truth + metadata

Pure standard-library (csv, math, json, argparse) so it runs without numpy.
"""

import argparse
import csv
import json
import math
import os
from typing import Dict, List, Tuple


# ----------------------------------------------------------------------------
# Raw grid loading
# ----------------------------------------------------------------------------
def _equation_kind(meta: dict) -> str:
    """Return the supported PDE time derivative kind for a metadata record."""
    category = str(meta.get("category", "")).lower()
    eq = " ".join((meta.get("equation") or {}).get("python", []))
    if "wave" in category or "u_tt" in eq:
        return "wave"
    return "heat"


def load_grid(path: str, meta: dict | None = None) -> Tuple[List[float], List[float], List[List[float]]]:
    """Load a labelled u(t, x) grid.

    Layout: header row = x grid (first cell 't/x'), first column = t labels.

    Returns:
        (ts, xs, U) where U[i][j] = u(t_i, x_j).
    """
    with open(path, newline="") as fp:
        rows = list(csv.reader(fp))
    xs = [float(v) for v in rows[0][1:]]
    body = rows[1:]
    ts = [float(r[0]) for r in body]
    U = [[float(v) for v in r[1:]] for r in body]
    return ts, xs, U


# ----------------------------------------------------------------------------
# Finite-difference operators
# ----------------------------------------------------------------------------
def u_t_central(U: List[List[float]], i: int, j: int, dt: float) -> float:
    return (U[i + 1][j] - U[i - 1][j]) / (2.0 * dt)


def u_tt_central(U: List[List[float]], i: int, j: int, dt: float) -> float:
    return (U[i + 1][j] - 2.0 * U[i][j] + U[i - 1][j]) / (dt * dt)


def u_xx_central(U: List[List[float]], i: int, j: int, dx: float) -> float:
    return (U[i][j + 1] - 2.0 * U[i][j] + U[i][j - 1]) / (dx * dx)


def u_x_left(row: List[float], dx: float) -> float:
    """2nd-order one-sided derivative at the left boundary (x = 0)."""
    return (-3.0 * row[0] + 4.0 * row[1] - row[2]) / (2.0 * dx)


def u_x_right(row: List[float], dx: float) -> float:
    """2nd-order one-sided derivative at the right boundary (x = L)."""
    return (3.0 * row[-1] - 4.0 * row[-2] + row[-3]) / (2.0 * dx)


# ----------------------------------------------------------------------------
# Recovery
# ----------------------------------------------------------------------------
def recover_forcing(
    ts: List[float],
    xs: List[float],
    U: List[List[float]],
    alpha: float,
    beta: float,
    gamma: float,
    equation_kind: str = "heat",
) -> List[Tuple[float, float]]:
    """Recover f(x_j) at every interior spatial point, averaged over interior time.

    Returns a list of (x_j, f_j) for j = 1 .. Nx-2.
    """
    Nt, Nx = len(U), len(U[0])
    dt = ts[1] - ts[0]
    dx = xs[1] - xs[0]

    points: List[Tuple[float, float]] = []
    for j in range(1, Nx - 1):
        acc = 0.0
        cnt = 0
        for i in range(1, Nt - 1):
            time_term = (
                u_tt_central(U, i, j, dt)
                if equation_kind == "wave"
                else u_t_central(U, i, j, dt)
            )
            uxx = u_xx_central(U, i, j, dx)
            acc += (time_term - alpha * uxx - beta * U[i][j]) / gamma
            cnt += 1
        points.append((xs[j], acc / cnt))
    return points


def boundary_series(
    ts: List[float],
    xs: List[float],
    U: List[List[float]],
    params: Dict[str, float],
) -> Tuple[List[Tuple[float, float]], float, float]:
    """Boundary measurement b(t_i) = average of left/right Robin combinations.

    Returns:
        (series, g_left_mean, g_right_mean) where series is [(t_i, b_i), ...]
        over interior time steps i = 1 .. Nt-2.
    """
    Nt = len(U)
    dx = xs[1] - xs[0]
    s_l = params.get("s_left", 1.0)
    s_r = params.get("s_right", 1.0)
    lam_l = params.get("lambda_left", 1.0)
    lam_r = params.get("lambda_right", 1.0)

    series: List[Tuple[float, float]] = []
    left_acc = right_acc = 0.0
    cnt = 0
    for i in range(1, Nt - 1):
        row = U[i]
        g_l = s_l * u_x_left(row, dx) + lam_l * row[0]
        g_r = s_r * u_x_right(row, dx) + lam_r * row[-1]
        series.append((ts[i], 0.5 * (g_l + g_r)))
        left_acc += g_l
        right_acc += g_r
        cnt += 1
    return series, left_acc / cnt, right_acc / cnt


def subsample(series: List[Tuple[float, float]], n: int) -> List[Tuple[float, float]]:
    """Evenly pick n items from series (used to align g rows with f rows)."""
    if len(series) <= n:
        return series + [series[-1]] * (n - len(series))
    step = len(series) / n
    return [series[min(int(k * step), len(series) - 1)] for k in range(n)]


# ----------------------------------------------------------------------------
# Ground-truth helpers (for verification only)
# ----------------------------------------------------------------------------
def eval_f_gt(expr: str, x: float):
    """Evaluate the JSON forcing expression at x (restricted namespace)."""
    ns = {
        "x": x,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "exp": math.exp,
        "sqrt": math.sqrt,
        "pi": math.pi,
        "np": math,
    }
    try:
        return eval(expr, {"__builtins__": {}}, ns)
    except Exception:
        return None


def rms(values: List[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values)) if values else float("nan")


# ----------------------------------------------------------------------------
# Dataset assembly / writing
# ----------------------------------------------------------------------------
def build_rows(
    grid_path: str, meta: dict
) -> Tuple[List[Dict[str, float]], dict]:
    """Build SR rows (t, x0, x1, x0_t, x1_t) from one raw grid."""
    p = meta["parameters"]
    alpha, beta, gamma = p["alpha"], p["beta"], p["gamma"]

    equation_kind = _equation_kind(meta)

    ts, xs, U = load_grid(grid_path, meta)
    f_points = recover_forcing(ts, xs, U, alpha, beta, gamma, equation_kind)
    g_series, g_left, g_right = boundary_series(ts, xs, U, p)
    g_rows = subsample(g_series, len(f_points))

    rows: List[Dict[str, float]] = []
    for (x0, x0_t), (t_g, x1_t) in zip(f_points, g_rows):
        rows.append(
            {"t": t_g, "x0": x0, "x1": t_g, "x0_t": x0_t, "x1_t": x1_t}
        )

    # Diagnostics vs ground truth
    f_expr = (meta.get("f") or {}).get("python", "")
    f_err = []
    for x0, x0_t in f_points:
        gt = eval_f_gt(f_expr, x0) if f_expr else None
        if gt is not None:
            f_err.append(x0_t - gt)
    g_vals = [v for _, v in g_rows]
    diag = {
        "grid": os.path.basename(grid_path),
        "equation_kind": equation_kind,
        "time_derivative": "u_tt" if equation_kind == "wave" else "u_t",
        "n_rows": len(rows),
        "f_recovery_rms_vs_gt": rms(f_err) if f_err else None,
        "f_recovery_max_abs_err": max((abs(e) for e in f_err), default=None),
        "g_left_mean": g_left,
        "g_right_mean": g_right,
        "g_target_mean": sum(g_vals) / len(g_vals),
        "g_gt_left": p.get("g_left"),
        "g_gt_right": p.get("g_right"),
    }
    return rows, diag


def write_csv(path: str, rows: List[Dict[str, float]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = ["t", "x0", "x1", "x0_t", "x1_t"]
    with open(path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{r[k]:.10g}" for k in fields})


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocess PDE grids into SR datasets")
    ap.add_argument("--problem", default="ID_01", help="Problem name (default: ID_01)")
    ap.add_argument("--data_root", default="data", help="Data root (default: data)")
    args = ap.parse_args()

    P = args.problem
    root = args.data_root
    meta_path = os.path.join(root, "json", f"{P}.json")
    indist_path = os.path.join(root, "2D", f"{P}.csv")
    ood_path = os.path.join(root, "2D", f"{P}_ood.csv")
    out_dir = os.path.join(root, "sr", P)

    with open(meta_path, encoding="utf-8") as fp:
        meta = json.load(fp)

    # In-distribution -> train + test_id; out-of-distribution -> test_ood
    indist_rows, indist_diag = build_rows(indist_path, meta)
    ood_rows, ood_diag = build_rows(ood_path, meta)

    write_csv(os.path.join(out_dir, f"{P}_train.csv"), indist_rows)
    write_csv(os.path.join(out_dir, f"{P}_test_id.csv"), indist_rows)
    write_csv(os.path.join(out_dir, f"{P}_test_ood.csv"), ood_rows)

    boundary = {
        "problem": P,
        "note": "g recovered inside the SR loop as the x1_t constant term; "
        "values below are direct finite-difference estimates for reference.",
        "in_distribution": indist_diag,
        "out_of_distribution": ood_diag,
    }
    with open(os.path.join(out_dir, f"{P}_boundary.json"), "w", encoding="utf-8") as fp:
        json.dump(boundary, fp, ensure_ascii=False, indent=2)

    # Console report
    print(f"[preprocess] problem={P}")
    print(f"  wrote {out_dir}/{P}_train.csv      ({len(indist_rows)} rows)")
    print(f"  wrote {out_dir}/{P}_test_id.csv    ({len(indist_rows)} rows)")
    print(f"  wrote {out_dir}/{P}_test_ood.csv   ({len(ood_rows)} rows)")
    print(f"  wrote {out_dir}/{P}_boundary.json")
    for tag, d in (("in-dist", indist_diag), ("ood", ood_diag)):
        rms_v = d["f_recovery_rms_vs_gt"]
        rms_s = f"{rms_v:.4f}" if rms_v is not None else "n/a"
        print(
            f"  [{tag}] f RMS vs GT={rms_s}  "
            f"g_left={d['g_left_mean']:.4f} g_right={d['g_right_mean']:.4f} "
            f"(GT {d['g_gt_left']}, {d['g_gt_right']})"
        )


if __name__ == "__main__":
    main()
