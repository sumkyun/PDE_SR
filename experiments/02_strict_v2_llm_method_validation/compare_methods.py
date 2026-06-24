#!/usr/bin/env python3
"""Compare strict_v2 forcing-shape recovery methods on common metrics."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from . import strict_v2_adapter as adapter  # type: ignore[import-not-found]
    from .pilot_utils import create_run_dir, write_json, write_run_config  # type: ignore[import-not-found]
    from .weak_form_pilot import TERMS, TERM_BY_ID, eval_expr, fit_terms, rank_terms  # type: ignore[import-not-found]
except ImportError:  # direct script/sibling import
    import strict_v2_adapter as adapter  # type: ignore[import-not-found]
    from pilot_utils import create_run_dir, write_json, write_run_config
    from weak_form_pilot import TERMS, TERM_BY_ID, eval_expr, fit_terms, rank_terms

PROJECT_ROOT = adapter.PROJECT_ROOT
DEFAULT_DENSE_N = 501


def safe_float(x: Any) -> float | None:
    try:
        v = float(x)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def dense_x(n: int = DEFAULT_DENSE_N) -> np.ndarray:
    return np.linspace(0.0, 1.0, n)


def forcing_true(problem: str, root: str | Path, xs: np.ndarray) -> np.ndarray:
    meta = adapter.load_problem_meta(problem, root)
    return adapter.eval_forcing_expr(meta, xs)


def nmse(pred: np.ndarray, true: np.ndarray) -> float | None:
    denom = float(np.sum(true * true))
    if denom <= 0:
        return None
    return float(np.sum((pred - true) ** 2) / denom)


def centered_corr(pred: np.ndarray, true: np.ndarray) -> float | None:
    p = pred - float(np.mean(pred))
    t = true - float(np.mean(true))
    denom = float(np.linalg.norm(p) * np.linalg.norm(t))
    if denom <= 0:
        return None
    return float(np.dot(p, t) / denom)


def calibrated_nmse(pred: np.ndarray, true: np.ndarray) -> float | None:
    try:
        A = np.vstack([pred, np.ones_like(pred)]).T
        a, b = np.linalg.lstsq(A, true, rcond=None)[0]
        cal = a * pred + b
        return nmse(cal, true)
    except Exception:
        return None


def sign_agreement(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.sign(pred) == np.sign(true)))


def shape_metrics(pred: np.ndarray, true: np.ndarray, xs: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    mask = np.isfinite(pred) & np.isfinite(true)
    pred = pred[mask]
    true = true[mask]
    x = xs[mask]
    if pred.size == 0:
        return {"f_nmse": None, "shape_corr": None, "calibrated_nmse": None, "sign_agreement": None, "argmax_error": None, "argmin_error": None}
    return {
        "f_nmse": nmse(pred, true),
        "shape_corr": centered_corr(pred, true),
        "calibrated_nmse": calibrated_nmse(pred, true),
        "sign_agreement": sign_agreement(pred, true),
        "argmax_error": abs(float(x[int(np.argmax(pred))]) - float(x[int(np.argmax(true))])),
        "argmin_error": abs(float(x[int(np.argmin(pred))]) - float(x[int(np.argmin(true))])),
        "pred_min": float(np.min(pred)),
        "pred_max": float(np.max(pred)),
        "true_min": float(np.min(true)),
        "true_max": float(np.max(true)),
    }


def predict_from_terms(coeffs: list[float], terms: list[dict[str, Any]], xs: np.ndarray) -> np.ndarray:
    out = np.zeros_like(xs, dtype=float)
    for coeff, term in zip(coeffs, terms):
        out += float(coeff) * eval_expr(str(term["expr"]), xs)
    return out


def row_for_prediction(method: str, problem: str, root: str | Path, xs: np.ndarray, pred: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    true = forcing_true(problem, root, xs)
    row = {
        "method": method,
        "problem": problem,
        "family": adapter.family_for_problem(problem, root),
        "status": "ok",
    }
    row.update(shape_metrics(pred, true, xs))
    if extra:
        row.update(extra)
    return row


def zero_row(problem: str, root: str | Path, xs: np.ndarray) -> dict[str, Any]:
    return row_for_prediction("zero_f", problem, root, xs, np.zeros_like(xs))


def weak_full_row(problem: str, root: str | Path, xs: np.ndarray) -> dict[str, Any]:
    fit = fit_terms(problem, TERMS, root)
    pred = predict_from_terms(fit["coeffs"], fit["terms"], xs)
    return row_for_prediction("weak_full_dictionary", problem, root, xs, pred, {"num_terms": len(fit["terms"]), "weak_rel_residual": fit.get("weak_rel_residual")})


def weak_topk_row(problem: str, root: str | Path, xs: np.ndarray, top_k: int) -> dict[str, Any]:
    ranked = rank_terms(problem, root, top_k=top_k)
    selected = [TERM_BY_ID[x["term_id"]] for x in ranked["ranked_terms"][:top_k]]
    fit = fit_terms(problem, selected, root)
    pred = predict_from_terms(fit["coeffs"], fit["terms"], xs)
    selected_exprs = " ; ".join(t["expr"] for t in fit["terms"])
    return row_for_prediction(f"weak_top{top_k}_deterministic", problem, root, xs, pred, {"num_terms": len(fit["terms"]), "weak_rel_residual": fit.get("weak_rel_residual"), "selected_exprs": selected_exprs})


def extract_return_expr(code: str) -> str:
    if "return" not in code:
        return code.strip()
    return code.split("return", 1)[1].strip().replace("\n", " ")


def iterative_predict(report_path: str | Path, xs: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    code = report["best_code_per_dim"]["x0_t"]
    params = report["best_params_per_dim"]["x0_t"]
    ns: dict[str, Any] = {}
    exec(code, ns)
    fn = ns["x0_t"]
    pred = np.asarray(fn(xs, np.zeros_like(xs), params), dtype=float)
    if pred.shape == ():
        pred = np.full_like(xs, float(pred), dtype=float)
    else:
        pred = np.broadcast_to(pred, xs.shape).astype(float, copy=False)
    expr = extract_return_expr(code)
    for i, p in enumerate(params):
        expr = expr.replace(f"params[{i}]", f"{float(p):.6g}")
    expr = re.sub(r"\s+", " ", expr)
    return pred, {"num_terms": len(params), "selected_exprs": expr, "nmse_ood": report.get("nmse_ood"), "nmse_final_t": report.get("nmse_final_t")}


def iterative_rows(
    run_spec: str,
    root: str | Path,
    xs: np.ndarray,
    allowed_problems: set[str] | None = None,
) -> list[dict[str, Any]]:
    if "=" in run_spec:
        name, path = run_spec.split("=", 1)
    else:
        p = Path(run_spec)
        name, path = p.name, run_spec
    run_root = Path(path)
    rows_path = run_root / "iterative_sr" / "rows.json"
    if not rows_path.exists():
        raise FileNotFoundError(f"iterative rows not found: {rows_path}")
    source_rows = json.loads(rows_path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for source in source_rows:
        problem = str(source.get("problem"))
        if allowed_problems is not None and problem not in allowed_problems:
            continue
        report_path = source.get("final_report_path")
        if not report_path or not Path(report_path).exists():
            # Paths may be absolute from before a folder rename; reconstruct under run_root.
            candidates = sorted((run_root / "iterative_sr" / "logs" / problem / "google_gemini-2.5-flash-lite").glob("*/report/final_report.json"))
            report_path = str(candidates[-1]) if candidates else None
        if not report_path:
            out.append({"method": name, "problem": problem, "family": adapter.family_for_problem(problem, root), "status": "missing_report"})
            continue
        try:
            pred, extra = iterative_predict(report_path, xs)
            row = row_for_prediction(name, problem, root, xs, pred, extra | {"source_status": source.get("status")})
        except Exception as exc:
            row = {"method": name, "problem": problem, "family": adapter.family_for_problem(problem, root), "status": "eval_error", "error": repr(exc)}
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = sorted({str(r.get("method")) for r in rows})
    out = []
    for method in methods:
        sub = [r for r in rows if r.get("method") == method and r.get("status") == "ok"]
        def vals(key: str):
            return [float(r[key]) for r in sub if safe_float(r.get(key)) is not None]
        corrs = vals("shape_corr")
        nmses = vals("f_nmse")
        cals = vals("calibrated_nmse")
        signs = vals("sign_agreement")
        out.append({
            "method": method,
            "rows_ok": len(sub),
            "mean_shape_corr": float(np.mean(corrs)) if corrs else None,
            "median_shape_corr": float(np.median(corrs)) if corrs else None,
            "shape_corr_ge_085": int(sum(c >= 0.85 for c in corrs)),
            "shape_corr_ge_070": int(sum(c >= 0.70 for c in corrs)),
            "mean_f_nmse": float(np.mean(nmses)) if nmses else None,
            "median_f_nmse": float(np.median(nmses)) if nmses else None,
            "f_nmse_le_020": int(sum(v <= 0.20 for v in nmses)),
            "mean_calibrated_nmse": float(np.mean(cals)) if cals else None,
            "mean_sign_agreement": float(np.mean(signs)) if signs else None,
        })
    return out


def report_text(summary: list[dict[str, Any]], rows: list[dict[str, Any]], args: argparse.Namespace) -> str:
    lines = [
        "# strict_v2 method comparison report",
        "",
        f"Created UTC: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"Problem scope: `{args.problem_scope}`",
        "",
        "## Aggregate metrics",
        "",
        "| method | rows | mean corr | median corr | corr>=0.85 | corr>=0.70 | mean f_nmse | median f_nmse | f_nmse<=0.20 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| {method} | {rows_ok} | {mean_shape_corr:.4g} | {median_shape_corr:.4g} | {shape_corr_ge_085} | {shape_corr_ge_070} | {mean_f_nmse:.4g} | {median_f_nmse:.4g} | {f_nmse_le_020} |".format(
                **{k: (0.0 if v is None and k.startswith(("mean", "median")) else v) for k, v in row.items()}
            )
        )
    lines.extend(["", "Shape correlation is centered Pearson correlation between true f(x) and recovered f_hat(x) on a dense grid.", ""])
    bad = sorted([r for r in rows if r.get("status") == "ok" and safe_float(r.get("shape_corr")) is not None], key=lambda r: float(r["shape_corr"]))[:12]
    if bad:
        lines.extend(["## Lowest shape-correlation rows", "", "| method | problem | family | corr | f_nmse | expression |", "|---|---|---|---:|---:|---|"])
        for r in bad:
            expr = str(r.get("selected_exprs") or "")
            if len(expr) > 100:
                expr = expr[:97] + "..."
            lines.append(f"| {r.get('method')} | {r.get('problem')} | {r.get('family')} | {float(r.get('shape_corr')):.4g} | {float(r.get('f_nmse')):.4g} | `{expr}` |")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare strict_v2 f-shape recovery methods")
    p.add_argument("--root", default="data/benchmarks/strict_v2")
    p.add_argument("--run-id", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--problem-scope", choices=["eight", "hard", "all"], default="eight")
    p.add_argument("--problems", nargs="*", default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--baselines", nargs="*", default=["zero", "weak_topk", "weak_full"], choices=["zero", "weak_topk", "weak_full"])
    p.add_argument("--iterative-run", action="append", default=[], help="NAME=path/to/run_root; may repeat")
    p.add_argument("--dense-n", type=int, default=DEFAULT_DENSE_N)
    return p.parse_args(argv)


def choose_problems(args: argparse.Namespace) -> list[str]:
    if args.problems:
        return adapter.list_strict_v2_problems(args.root, pilot_problem_ids=args.problems)
    if args.problem_scope == "eight":
        return adapter.PILOT_PROBLEMS
    if args.problem_scope == "hard":
        return ["WBENCH_STRICT_V2_027", "WBENCH_STRICT_V2_100"]
    return adapter.list_strict_v2_problems(args.root)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    problems = choose_problems(args)
    if args.output_dir:
        out_dir = Path(args.output_dir)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=False)
    else:
        out_dir = create_run_dir(run_id=args.run_id) / "comparison"
        out_dir.mkdir(parents=True, exist_ok=False)
    xs = dense_x(args.dense_n)
    rows: list[dict[str, Any]] = []
    for i, problem in enumerate(problems, start=1):
        adapter.validate_solver_trace_contract(problem, args.root)
        print(f"[baseline] {i}/{len(problems)} {problem}", flush=True)
        if "zero" in args.baselines:
            rows.append(zero_row(problem, args.root, xs))
        if "weak_topk" in args.baselines:
            try:
                rows.append(weak_topk_row(problem, args.root, xs, args.top_k))
            except Exception as exc:
                rows.append({"method": f"weak_top{args.top_k}_deterministic", "problem": problem, "family": adapter.family_for_problem(problem, args.root), "status": "eval_error", "error": repr(exc)})
        if "weak_full" in args.baselines:
            try:
                rows.append(weak_full_row(problem, args.root, xs))
            except Exception as exc:
                rows.append({"method": "weak_full_dictionary", "problem": problem, "family": adapter.family_for_problem(problem, args.root), "status": "eval_error", "error": repr(exc)})
    allowed_problems = set(problems)
    for spec in args.iterative_run:
        print(f"[iterative-run] {spec}", flush=True)
        rows.extend(iterative_rows(spec, args.root, xs, allowed_problems=allowed_problems))
    summary = summarize_rows(rows)
    write_csv(out_dir / "rows.csv", rows)
    write_csv(out_dir / "summary.csv", summary)
    write_json(out_dir / "rows.json", rows)
    write_json(out_dir / "summary.json", {"args": vars(args), "problem_count": len(problems), "summary": summary})
    write_run_config(out_dir, method="comparison", root=args.root, model="non_llm_or_external_runs", problems=problems, extra={"problem_scope": args.problem_scope, "baselines": args.baselines, "iterative_runs": args.iterative_run})
    (out_dir / "REPORT.md").write_text(report_text(summary, rows, args), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "problem_count": len(problems), "summary": summary}, indent=2))
    return {"out_dir": str(out_dir), "summary": summary}


if __name__ == "__main__":
    main()
