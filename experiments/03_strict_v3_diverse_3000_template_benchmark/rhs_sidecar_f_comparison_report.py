#!/usr/bin/env python3
"""Build true-f vs LLM-found-f comparison artifacts for RHS-sidecar runs.

The strict_v3 RHS sidecar adapter exposes ``x0_t`` as the forcing target
``f(x)``.  This script evaluates each run's best discovered ``x0_t`` code on
that same sidecar-derived grid, then writes numeric metrics, pointwise values,
and plot/table artifacts for Markdown/LaTeX reports.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import sys
STRICT_V2_DIR = Path(__file__).resolve().parents[1] / "02_strict_v2_llm_method_validation"
if str(STRICT_V2_DIR) not in sys.path:
    sys.path.insert(0, str(STRICT_V2_DIR))
import strict_v2_adapter as adapter  # noqa: E402
import rhs_sidecar_adapter  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "benchmarks" / "strict_v3_diverse_300x2"
DEFAULT_SIDECAR_ROOT = PROJECT_ROOT / "results" / "derivative_traces" / "strict_v3_diverse_300x2"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results" / "strict_v3_rhs_sidecar_llm"
DEFAULT_LATEX_DIR = PROJECT_ROOT / "latex"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def latest_run(prefix: str) -> Path:
    candidates = sorted(DEFAULT_RESULTS_ROOT.glob(f"{prefix}*"), key=lambda p: p.stat().st_mtime_ns)
    if not candidates:
        raise FileNotFoundError(f"no run dir matching {prefix!r} under {DEFAULT_RESULTS_ROOT}")
    return candidates[-1]


def extract_return_expr(code: str) -> str:
    for line in str(code or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("return "):
            return stripped[len("return ") :].strip()
    return ""


def substitute_params(expr: str, params: list[float]) -> str:
    out = str(expr or "")
    for idx, value in enumerate(params):
        out = out.replace(f"params[{idx}]", f"({float(value):.12g})")
    return out


def compact_expr(expr: str, limit: int = 210) -> str:
    text = re.sub(r"\s+", " ", str(expr or "")).strip()
    text = text.replace("np.", "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _safe_import(name: str, globals_: dict[str, Any] | None = None, locals_: dict[str, Any] | None = None, fromlist: tuple[str, ...] = (), level: int = 0) -> Any:
    if name == "numpy":
        return np
    raise ImportError(f"blocked import in generated equation: {name}")


def eval_generated_code(code: str, params: list[float], x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
    local: dict[str, Any] = {}
    safe_builtins = {
        "__import__": _safe_import,
        "abs": abs,
        "float": float,
        "int": int,
        "max": max,
        "min": min,
        "pow": pow,
        "sum": sum,
    }
    exec(str(code), {"np": np, "__builtins__": safe_builtins}, local)  # noqa: S102 - local experiment artifact
    func = local.get("x0_t")
    if func is None:
        raise ValueError("generated code did not define x0_t")
    y_hat = func(x0, x1, params)
    arr = np.asarray(y_hat, dtype=float)
    if arr.shape == ():
        arr = np.full_like(x0, float(arr), dtype=float)
    return arr.reshape(x0.shape)


def corrcoef(y_hat: np.ndarray, y_true: np.ndarray) -> float:
    if float(np.std(y_hat)) <= 0.0 or float(np.std(y_true)) <= 0.0:
        return float("nan")
    return float(np.corrcoef(y_hat, y_true)[0, 1])


def metrics(y_hat: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    err = y_hat - y_true
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    rmse = float(math.sqrt(mse))
    max_abs = float(np.max(np.abs(err)))
    var = float(np.var(y_true))
    denom_l2 = float(np.linalg.norm(y_true))
    sign_true = np.sign(y_true)
    sign_hat = np.sign(y_hat)
    return {
        "f_mse": mse,
        "f_rmse": rmse,
        "f_mae": mae,
        "f_max_abs": max_abs,
        "f_nmse_centered": float(mse / (var + 1.0e-30)),
        "f_rel_l2": float(np.linalg.norm(err) / (denom_l2 + 1.0e-30)),
        "f_corr": corrcoef(y_hat, y_true),
        "f_sign_match_fraction": float(np.mean(sign_true == sign_hat)),
    }


def fmt_sci(value: Any, digits: int = 2) -> str:
    try:
        value = float(value)
    except Exception:
        return "n/a"
    if math.isnan(value):
        return "nan"
    return f"{value:.{digits}e}"


def fmt_float(value: Any, digits: int = 3) -> str:
    try:
        value = float(value)
    except Exception:
        return "n/a"
    if math.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def latex_escape(text: Any) -> str:
    s = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in s)


def problem_meta(problem: str, root: Path) -> dict[str, Any]:
    family = adapter.family_for_problem(problem, root)
    return read_json(root / family / "json" / f"{problem}.json")


def analyze_run(run_dir: Path, *, root: Path, sidecar_root: Path, values_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary = read_json(run_dir / "iterative_sr" / "summary.json")
    rows = read_json(run_dir / "iterative_sr" / "rows.json")
    out_rows: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []
    values_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        problem = str(row["problem"])
        family = adapter.family_for_problem(problem, root)
        report_path = Path(row["final_report_path"])
        report = read_json(report_path)
        code = str((report.get("best_code_per_dim") or {}).get("x0_t") or "")
        params = [float(x) for x in ((report.get("best_params_per_dim") or {}).get("x0_t") or [])]
        return_expr = extract_return_expr(code)
        f_hat_expr = substitute_params(return_expr, params)
        train, _, _ = rhs_sidecar_adapter.load_dataframes(problem, root=root, sidecar_root=sidecar_root)
        x0 = train["x0"].to_numpy(dtype=float)
        x1 = train["x1"].to_numpy(dtype=float)
        y_true = train["x0_t"].to_numpy(dtype=float)
        y_hat = eval_generated_code(code, params, x0, x1)
        m = metrics(y_hat, y_true)
        meta = problem_meta(problem, root)
        true_expr = str((meta.get("f") or meta.get("forcing_term") or {}).get("python") or "")
        gen = meta.get("generation") or {}
        result = {
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "family": family,
            "problem": problem,
            "status": row.get("status"),
            "llm_success": bool(row.get("llm_success")),
            "evolution_num": int(report.get("evolution_num") or summary.get("evolution_num") or 0),
            "best_iteration": report.get("best_iteration"),
            "best_score_x0_mse_reported": (report.get("best_scores_per_dim") or {}).get("x0_t"),
            "nmse_ood": report.get("nmse_ood"),
            "nmse_final_t": report.get("nmse_final_t"),
            "f_scale": gen.get("f_scale"),
            "candidate_family": gen.get("candidate_family"),
            "case_token": ((gen.get("diversity") or {}).get("case_token")),
            "true_f_expr": true_expr,
            "llm_f_hat_expr": f_hat_expr,
            "llm_f_hat_return_expr": return_expr,
            "best_params_x0_t": json.dumps(params, ensure_ascii=False),
            "best_code_x0_t": code,
            "n_grid": int(y_true.size),
            **m,
            "report_path": str(report_path),
        }
        out_rows.append(result)

        with (values_dir / f"{problem}.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=["x", "f_true", "f_hat", "error"])
            writer.writeheader()
            for xi, yt, yp in zip(x0, y_true, y_hat):
                writer.writerow({"x": xi, "f_true": yt, "f_hat": yp, "error": yp - yt})

        for target in (0.10, 0.25, 0.50, 0.75, 0.90):
            idx = int(np.argmin(np.abs(x0 - target)))
            point_rows.append(
                {
                    "family": family,
                    "problem": problem,
                    "x": float(x0[idx]),
                    "f_true": float(y_true[idx]),
                    "f_hat": float(y_hat[idx]),
                    "error": float(y_hat[idx] - y_true[idx]),
                }
            )
    return out_rows, point_rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family"])].append(row)
    family_summary: dict[str, Any] = {}
    for family, items in sorted(by_family.items()):
        def arr(key: str) -> np.ndarray:
            return np.asarray([float(r[key]) for r in items], dtype=float)

        best = min(items, key=lambda r: float(r["f_mse"]))
        worst = max(items, key=lambda r: float(r["f_mse"]))
        family_summary[family] = {
            "case_count": len(items),
            "llm_success_count": sum(1 for r in items if r.get("status") == "llm_success"),
            "f_mse_mean": float(np.mean(arr("f_mse"))),
            "f_mse_median": float(np.median(arr("f_mse"))),
            "f_mse_min": float(np.min(arr("f_mse"))),
            "f_mse_max": float(np.max(arr("f_mse"))),
            "f_nmse_centered_mean": float(np.mean(arr("f_nmse_centered"))),
            "f_nmse_centered_median": float(np.median(arr("f_nmse_centered"))),
            "f_corr_median": float(np.nanmedian(arr("f_corr"))),
            "f_corr_min": float(np.nanmin(arr("f_corr"))),
            "f_rel_l2_median": float(np.median(arr("f_rel_l2"))),
            "f_sign_match_fraction_mean": float(np.mean(arr("f_sign_match_fraction"))),
            "rollout_nmse_ood_median": float(np.median(arr("nmse_ood"))),
            "rollout_nmse_final_t_median": float(np.median(arr("nmse_final_t"))),
            "best_by_f_mse": best["problem"],
            "worst_by_f_mse": worst["problem"],
        }
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": len(rows),
        "status_counts": dict(Counter(str(r.get("status")) for r in rows)),
        "family_summary": family_summary,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_family(rows: list[dict[str, Any]], values_dir: Path, figure_path: Path, family: str) -> None:
    items = [row for row in rows if row["family"] == family]
    items = sorted(items, key=lambda r: str(r["problem"]))
    if not items:
        return
    n = len(items)
    cols = 2
    fig, axes = plt.subplots(math.ceil(n / cols), cols, figsize=(10.5, 2.2 * math.ceil(n / cols)), sharex=True)
    axes_arr = np.asarray(axes).reshape(-1)
    for ax, row in zip(axes_arr, items):
        data = np.genfromtxt(values_dir / f"{row['problem']}.csv", delimiter=",", names=True)
        ax.plot(data["x"], data["f_true"], color="#1f77b4", lw=1.4, label="true f")
        ax.plot(data["x"], data["f_hat"], color="#d62728", lw=1.2, ls="--", label="LLM f_hat")
        ax.axhline(0.0, color="0.75", lw=0.5)
        title = f"{row['problem']}  MSE={fmt_sci(row['f_mse'], 1)}  corr={fmt_float(row['f_corr'], 2)}"
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes_arr[n:]:
        ax.axis("off")
    handles, labels = axes_arr[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=9)
    fig.suptitle(f"{family.capitalize()} 10 RHS-sidecar cases: true f vs LLM f_hat", fontsize=12, y=0.995)
    fig.supxlabel("x", fontsize=10)
    fig.supylabel("forcing value", fontsize=10)
    fig.tight_layout(rect=(0.02, 0.02, 1.0, 0.96))
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path)
    png_path = figure_path.with_suffix(".png")
    fig.savefig(png_path, dpi=180)
    plt.close(fig)


def write_latex_tables(rows: list[dict[str, Any]], summary: dict[str, Any], point_rows: list[dict[str, Any]], latex_dir: Path) -> None:
    tables_dir = latex_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"계열 & case & 성공 & 평균 $f$ MSE & 중앙 $f$ NMSE & 중앙 corr & 중앙 rollout NMSE \\",
        r"\midrule",
    ]
    for family, item in sorted((summary.get("family_summary") or {}).items()):
        lines.append(
            f"{latex_escape(family)} & {item['case_count']} & {item['llm_success_count']} & "
            f"\\sci{{{fmt_sci(item['f_mse_mean'], 2)}}} & \\sci{{{fmt_sci(item['f_nmse_centered_median'], 2)}}} & "
            f"{fmt_float(item['f_corr_median'], 3)} & \\sci{{{fmt_sci(item['rollout_nmse_ood_median'], 2)}}} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tables_dir / "npz_f_comparison_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"계열 & case & $f$ MSE & $f$ NMSE & MAE & corr & OOD NMSE \\",
        r"\midrule",
    ]
    for row in sorted(rows, key=lambda r: (r["family"], r["problem"])):
        short = row["problem"].replace("HSTRICTV3D_", "H_").replace("WSTRICTV3D_", "W_")
        lines.append(
            f"{latex_escape(row['family'])} & {latex_escape(short)} & "
            f"\\sci{{{fmt_sci(row['f_mse'], 2)}}} & \\sci{{{fmt_sci(row['f_nmse_centered'], 2)}}} & "
            f"\\sci{{{fmt_sci(row['f_mae'], 2)}}} & {fmt_float(row['f_corr'], 3)} & \\sci{{{fmt_sci(row['nmse_ood'], 2)}}} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tables_dir / "npz_f_comparison_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Representative formula table: best and worst f-MSE cases per family.
    reps: list[dict[str, Any]] = []
    for family in sorted({r["family"] for r in rows}):
        items = [r for r in rows if r["family"] == family]
        reps.append(min(items, key=lambda r: float(r["f_mse"])))
        reps.append(max(items, key=lambda r: float(r["f_mse"])))
    lines = [
        r"\begin{tabular}{p{0.11\textwidth}p{0.13\textwidth}p{0.34\textwidth}p{0.34\textwidth}}",
        r"\toprule",
        r"구분 & case & 실제 $f(x)$ & LLM $\hat f(x)$ \\",
        r"\midrule",
    ]
    for row in reps:
        label = "best" if row is min([r for r in rows if r["family"] == row["family"]], key=lambda r: float(r["f_mse"])) else "worst"
        case = row["problem"].replace("HSTRICTV3D_", "H_").replace("WSTRICTV3D_", "W_")
        lines.append(
            f"{latex_escape(row['family'] + '/' + label)} & {latex_escape(case)} & "
            f"\\scriptsize\\texttt{{{latex_escape(compact_expr(row['true_f_expr'], 135))}}} & "
            f"\\scriptsize\\texttt{{{latex_escape(compact_expr(row['llm_f_hat_expr'], 135))}}} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tables_dir / "npz_f_formula_examples.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Sample values for the same representative cases at x=0.1,0.5,0.9.
    rep_keys = {(r["family"], r["problem"]) for r in reps}
    sample_points = [p for p in point_rows if (p["family"], p["problem"]) in rep_keys and p["x"] in {0.1, 0.5, 0.9}]
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"계열 & case & $x$ & 실제 $f$ & LLM $\hat f$ & 차이 \\",
        r"\midrule",
    ]
    for p in sorted(sample_points, key=lambda x: (x["family"], x["problem"], x["x"])):
        case = p["problem"].replace("HSTRICTV3D_", "H_").replace("WSTRICTV3D_", "W_")
        lines.append(
            f"{latex_escape(p['family'])} & {latex_escape(case)} & {p['x']:.2f} & "
            f"{p['f_true']:.3g} & {p['f_hat']:.3g} & {p['error']:.3g} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tables_dir / "npz_f_point_examples.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heat-run", type=Path, default=latest_run("heat10_rhs_sidecar_10iter_nohyp_"))
    parser.add_argument("--wave-run", type=Path, default=latest_run("wave10_rhs_sidecar_10iter_nohyp_"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--sidecar-root", type=Path, default=DEFAULT_SIDECAR_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--latex-dir", type=Path, default=DEFAULT_LATEX_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (DEFAULT_RESULTS_ROOT / f"f_comparison_heat10_wave10_{timestamp}")
    out_dir = out_dir.resolve()
    values_dir = out_dir / "full_values"

    rows: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    for run_dir in (args.heat_run.resolve(), args.wave_run.resolve()):
        run_rows, run_points = analyze_run(run_dir, root=args.root.resolve(), sidecar_root=args.sidecar_root.resolve(), values_dir=values_dir)
        rows.extend(run_rows)
        points.extend(run_points)

    rows = sorted(rows, key=lambda r: (r["family"], r["problem"]))
    points = sorted(points, key=lambda r: (r["family"], r["problem"], r["x"]))
    summary = aggregate(rows)
    summary["heat_run"] = str(args.heat_run.resolve())
    summary["wave_run"] = str(args.wave_run.resolve())
    summary["output_dir"] = str(out_dir)

    write_json(out_dir / "f_comparison_rows.json", rows)
    write_csv(out_dir / "f_comparison_rows.csv", rows)
    write_json(out_dir / "f_comparison_points.json", points)
    write_csv(out_dir / "f_comparison_points.csv", points)
    write_json(out_dir / "summary.json", summary)

    figures_dir = args.latex_dir.resolve() / "figures"
    plot_family(rows, values_dir, figures_dir / "npz_f_compare_heat10_grid.pdf", "heat")
    plot_family(rows, values_dir, figures_dir / "npz_f_compare_wave10_grid.pdf", "wave")
    write_latex_tables(rows, summary, points, args.latex_dir.resolve())

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
