#!/usr/bin/env python3
"""Numerically solve diverse f(x), g candidates and keep valid wave benchmarks.

Reads data/wave_f_candidates.json, combines selected f candidates with g values,
solves the 1D forced wave equation, filters by numerical/recovery diagnostics,
and writes only accepted cases to the standard project layout.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gen_data.generate_wave_benchmark import (  # noqa: E402
    boundary_stats,
    preprocess_problem,
    random_ic_robin,
    recover_forcing_np,
    solve_wave,
    write_grid_csv,
)


def safe_eval_expr(expr: str, xs: np.ndarray) -> np.ndarray:
    ns = {
        "x": xs,
        "pi": math.pi,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "np": np,
    }
    out = eval(expr, {"__builtins__": {}}, ns)
    if np.isscalar(out):
        out = np.full_like(xs, float(out), dtype=float)
    return np.asarray(out, dtype=float)


def g_label(g: float) -> str:
    sign = "P" if g >= 0 else "M"
    return f"G{sign}{abs(g):.2f}".replace(".", "P")


def write_meta(path: Path, *, name: str, f_expr: str, f_candidate: dict, g: float, args, local_id: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "ode_id": args.pde_id_base + local_id,
        "pde_id": args.pde_id_base + local_id,
        "name": name,
        "dimension": 1,
        "category": "Wave Equation",
        "description": "Generated from diverse forcing candidate pool; shared Robin g_left=g_right.",
        "equation": {"python": [f"u_tt = {args.alpha} * u_xx + {args.beta} * u + {args.gamma} * f"]},
        "parameters": {
            "alpha": args.alpha,
            "beta": args.beta,
            "gamma": args.gamma,
            "s_left": args.s_left,
            "s_right": args.s_right,
            "lambda_left": args.lambda_left,
            "lambda_right": args.lambda_right,
            "g_left": g,
            "g_right": g,
            "u_t(x,0)": 0.0,
        },
        "f": {"python": f_expr},
        "forcing_term": {"python": f_expr},
        "time_domain": {
            "t_start": 0.0,
            "t_end": args.t_id_end,
            "t_ood_end": args.t_ood_end,
            "dt": args.dt_solve,
            "snapshot_dt": args.snapshot_dt,
            "L": args.length,
        },
        "generation": {
            "script": "gen_data/solve_f_candidate_benchmarks.py",
            "source_candidate_id": f_candidate["id"],
            "source_family": f_candidate["family"],
            "source_difficulty": f_candidate["difficulty"],
            "g": g,
            "ic_seed": args.ic_seed_base + local_id,
            "ic_amp": args.ic_amp,
            "ic_modes": args.ic_modes,
        },
    }
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def assess(expr: str, g: float, ts: np.ndarray, xs: np.ndarray, U_ood: np.ndarray, n_id: int, args) -> dict:
    failed = {"accepted": False, "reason": "unknown"}
    if not np.all(np.isfinite(U_ood)):
        return {**failed, "reason": "nonfinite_solution"}
    U_id = U_ood[:n_id]
    f_full = safe_eval_expr(expr, xs)
    f_rms = float(np.sqrt(np.mean(f_full[1:-1] ** 2)))
    u_rms_id = float(np.sqrt(np.mean(U_id ** 2)))
    u_rms_ood = float(np.sqrt(np.mean(U_ood ** 2)))
    u_max_abs = float(np.max(np.abs(U_ood)))
    early = float(np.sqrt(np.mean(U_ood[: max(2, n_id // 4)] ** 2)))
    growth_ratio = u_rms_ood / max(early, 1e-12)

    x_int, f_rec_id = recover_forcing_np(U_id, ts[:n_id], xs, alpha=args.alpha, beta=args.beta, gamma=args.gamma)
    _, f_rec_ood = recover_forcing_np(U_ood, ts, xs, alpha=args.alpha, beta=args.beta, gamma=args.gamma)
    f_gt = safe_eval_expr(expr, x_int)
    rec_rms_id = float(np.sqrt(np.mean((f_rec_id - f_gt) ** 2)))
    rec_rms_ood = float(np.sqrt(np.mean((f_rec_ood - f_gt) ** 2)))
    gt_rms = max(float(np.sqrt(np.mean(f_gt ** 2))), 1e-12)
    rec_rel_id = rec_rms_id / gt_rms
    rec_rel_ood = rec_rms_ood / gt_rms
    g_mean, g_left, g_right, g_gap = boundary_stats(
        U_id, ts[:n_id], xs,
        s_left=args.s_left, s_right=args.s_right,
        lambda_left=args.lambda_left, lambda_right=args.lambda_right,
    )
    g_err = abs(g_mean - g)

    checks = [
        (f_rms >= args.min_f_rms, "forcing_too_small"),
        (u_rms_id >= args.min_u_rms, "solution_too_small"),
        (u_max_abs <= args.max_abs_u, "solution_too_large"),
        (growth_ratio <= args.max_growth_ratio, "growth_ratio_too_large"),
        (rec_rms_id <= args.max_recovery_rms_id, "id_recovery_rms_too_large"),
        (rec_rel_id <= args.max_recovery_rel_id, "id_recovery_rel_too_large"),
        (rec_rms_ood <= args.max_recovery_rms_ood, "ood_recovery_rms_too_large"),
        (rec_rel_ood <= args.max_recovery_rel_ood, "ood_recovery_rel_too_large"),
        (g_err <= args.max_g_avg_abs_err, "g_average_error_too_large"),
        (g_gap <= args.max_g_side_gap, "g_left_right_gap_too_large"),
    ]
    accepted = True
    reason = "accepted"
    for ok, why in checks:
        if not ok:
            accepted = False
            reason = why
            break
    return {
        "accepted": accepted,
        "reason": reason,
        "f_rms": f_rms,
        "u_rms_id": u_rms_id,
        "u_rms_ood": u_rms_ood,
        "u_max_abs": u_max_abs,
        "growth_ratio": growth_ratio,
        "recovery_rms_id": rec_rms_id,
        "recovery_rel_id": rec_rel_id,
        "recovery_rms_ood": rec_rms_ood,
        "recovery_rel_ood": rec_rel_ood,
        "g_mean_id": g_mean,
        "g_left_id": g_left,
        "g_right_id": g_right,
        "g_avg_abs_err_id": g_err,
        "g_side_gap_id": g_gap,
    }


def parse_args():
    ap = argparse.ArgumentParser(description="Solve/filter f-candidate wave benchmarks by shard")
    ap.add_argument("--candidate-json", default="data/wave_f_candidates.json")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--start", type=int, default=1, help="1-based inclusive candidate index")
    ap.add_argument("--end", type=int, default=100, help="1-based inclusive candidate index")
    ap.add_argument("--g-values", default="-2,-1,0,1,2")
    ap.add_argument("--prefix", default="WBENCH")
    ap.add_argument("--shard-name", default="shard")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--preprocess", action="store_true")
    ap.add_argument("--max-accept", type=int, default=0, help="0 means no limit")

    ap.add_argument("--nx", type=int, default=101)
    ap.add_argument("--length", type=float, default=1.0)
    ap.add_argument("--snapshot-dt", type=float, default=0.01)
    ap.add_argument("--dt-solve", type=float, default=0.001)
    ap.add_argument("--t-id-end", type=float, default=1.0)
    ap.add_argument("--t-ood-end", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--beta", type=float, default=-0.03)
    ap.add_argument("--gamma", type=float, default=0.04)
    ap.add_argument("--s-left", type=float, default=1.0)
    ap.add_argument("--s-right", type=float, default=1.0)
    ap.add_argument("--lambda-left", type=float, default=1.0)
    ap.add_argument("--lambda-right", type=float, default=1.0)
    ap.add_argument("--pde-id-base", type=int, default=400000)
    ap.add_argument("--ic-seed-base", type=int, default=910000)
    ap.add_argument("--ic-amp", type=float, default=0.22)
    ap.add_argument("--ic-modes", type=int, default=12)

    ap.add_argument("--min-f-rms", type=float, default=0.20)
    ap.add_argument("--min-u-rms", type=float, default=0.02)
    ap.add_argument("--max-abs-u", type=float, default=60.0)
    ap.add_argument("--max-growth-ratio", type=float, default=16.0)
    ap.add_argument("--max-recovery-rms-id", type=float, default=0.55)
    ap.add_argument("--max-recovery-rel-id", type=float, default=0.28)
    ap.add_argument("--max-recovery-rms-ood", type=float, default=0.75)
    ap.add_argument("--max-recovery-rel-ood", type=float, default=0.35)
    ap.add_argument("--max-g-avg-abs-err", type=float, default=0.25)
    ap.add_argument("--max-g-side-gap", type=float, default=0.55)
    return ap.parse_args()


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    payload = json.loads(Path(args.candidate_json).read_text(encoding="utf-8"))
    candidates = payload["candidates"][args.start - 1: args.end]
    g_values = [float(v) for v in args.g_values.split(",") if v.strip()]
    xs = np.linspace(0.0, args.length, args.nx)
    n_id = int(round(args.t_id_end / args.snapshot_dt)) + 1
    accepted = []
    rejected = []
    local_counter = 0

    for c in candidates:
        expr = c["f"]["python"]
        f_values = safe_eval_expr(expr, xs)
        if not np.all(np.isfinite(f_values)):
            rejected.append({"candidate": c["id"], "reason": "nonfinite_f"})
            continue
        cand_index = int(c["id"].split("_")[-1])
        for g in g_values:
            local_counter += 1
            name = f"{args.prefix}_{cand_index:03d}_{g_label(g)}"
            if args.max_accept and len(accepted) >= args.max_accept:
                break
            if not args.overwrite and (data_root / "json" / f"{name}.json").exists():
                continue
            ic_seed = args.ic_seed_base + cand_index * 100 + int(round((g + 10.0) * 10))
            u0 = random_ic_robin(
                xs,
                lambda_left=args.lambda_left,
                lambda_right=args.lambda_right,
                g_left=g,
                g_right=g,
                n_modes=args.ic_modes,
                amp=args.ic_amp,
                seed=ic_seed,
                s_left=args.s_left,
                s_right=args.s_right,
            )
            ts, U_ood = solve_wave(
                xs=xs,
                snapshot_dt=args.snapshot_dt,
                t_end=args.t_ood_end,
                dt_solve=args.dt_solve,
                initial_u=u0,
                initial_velocity=0.0,
                f_values=f_values,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                s_left=args.s_left,
                s_right=args.s_right,
                lambda_left=args.lambda_left,
                lambda_right=args.lambda_right,
                g_left=g,
                g_right=g,
            )
            diag = assess(expr, g, ts, xs, U_ood, n_id, args)
            rec = {"problem": name, "candidate_id": c["id"], "family": c["family"], "difficulty": c["difficulty"], "g": g, "diagnostics": diag}
            if not diag["accepted"]:
                rejected.append(rec)
                print(f"[reject] {name} {diag['reason']} rec={diag.get('recovery_rms_id')} rel={diag.get('recovery_rel_id')}")
                continue
            write_meta(data_root / "json" / f"{name}.json", name=name, f_expr=expr, f_candidate=c, g=g, args=args, local_id=cand_index * 10 + int((g + 10) * 10))
            write_grid_csv(data_root / "2D" / f"{name}.csv", ts[:n_id], xs, U_ood[:n_id])
            write_grid_csv(data_root / "2D" / f"{name}_ood.csv", ts, xs, U_ood)
            if args.preprocess:
                preprocess_problem(data_root, name)
            accepted.append(rec)
            print(f"[accept] {name} fam={c['family']} g={g:g} rec={diag['recovery_rms_id']:.4g} rel={diag['recovery_rel_id']:.4g} umax={diag['u_max_abs']:.3g}")
        if args.max_accept and len(accepted) >= args.max_accept:
            break

    shard_dir = data_root / "benchmark_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out = shard_dir / f"{args.shard_name}.json"
    out.write_text(json.dumps({"args": vars(args), "accepted": accepted, "rejected": rejected}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] shard={args.shard_name} accepted={len(accepted)} rejected={len(rejected)} manifest={out}")


if __name__ == "__main__":
    main()
