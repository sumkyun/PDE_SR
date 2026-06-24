#!/usr/bin/env python3
"""Run strict_v2 symbolic-recovery hypotheses on f-sample targets.

The sweep deliberately separates clean and leaky diagnostics:

- Clean variants select formulas only from strict_v2 SR CSV f samples (`x0_t`)
  and held-out ID CSV rows.  The hidden generator expression is used only for
  evaluation/diagnostics.
- `oracle_family_gate` is explicitly leaky: it gates the search library by the
  generator candidate family.  It is an upper-bound diagnostic for whether a
  good family classifier would materially help symbolic recovery.

This script is designed to answer: does improving numeric f(x) fit also improve
formula/symbol recovery, and which hypothesis is actually useful?
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from . import strict_v2_adapter as adapter  # type: ignore[import-not-found]
    from .pilot_utils import create_run_dir, write_json, write_run_config  # type: ignore[import-not-found]
    from .weak_form_pilot import TERMS as LEGACY_TERMS, eval_expr  # type: ignore[import-not-found]
except ImportError:  # direct script/sibling import
    import strict_v2_adapter as adapter  # type: ignore[import-not-found]
    from pilot_utils import create_run_dir, write_json, write_run_config
    from weak_form_pilot import TERMS as LEGACY_TERMS, eval_expr

EPS = 1e-12
DEFAULT_ROOT = "data/benchmarks/strict_v2"
DEFAULT_DENSE_N = 501


@dataclass(frozen=True)
class Term:
    term_id: str
    expr: str
    family: str


@dataclass
class FitCandidate:
    selected_terms: list[Term]
    coeffs: np.ndarray
    val_nmse: float
    complexity: float
    score: float


def nmse(pred: np.ndarray, true: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    return float(np.sum((pred - true) ** 2) / (np.sum(true * true) + EPS))


def _dedupe_terms(terms: Iterable[Term]) -> list[Term]:
    out: list[Term] = []
    seen: set[str] = set()
    for term in terms:
        key = re.sub(r"\s+", "", term.expr)
        if key in seen:
            continue
        seen.add(key)
        out.append(Term(f"{term.term_id.split('_')[0]}_{len(out) + 1:04d}", term.expr, term.family))
    return out


def legacy_terms() -> list[Term]:
    return [Term(t.term_id, t.expr, t.family) for t in LEGACY_TERMS]


def make_terms(mode: str) -> list[Term]:
    terms: list[Term] = []

    def add(family: str, expr: str) -> None:
        terms.append(Term(f"{mode}_{len(terms) + 1:04d}", expr, family))

    if mode in {"fourier", "fourier_poly", "bump_fourier", "mixed_light", "expanded_all"}:
        add("const", "1")
        for k in range(1, 9):
            add(f"sin{k}", f"np.sin({k}*np.pi*x0)")
            add(f"cos{k}", f"np.cos({k}*np.pi*x0)")

    if mode in {"poly", "fourier_poly", "mixed_light", "expanded_all"}:
        add("const", "1")
        for power in range(1, 6 if mode == "poly" else 5):
            add(f"poly_x{power}", f"x0**{power}")
            add(f"poly_c{power}", f"(x0-0.5)**{power}")

    centers = [round(float(x), 2) for x in np.arange(0.05, 0.951, 0.05)]
    widths = [0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32]

    if mode in {"gaussian", "bump_fourier", "mixed_light", "expanded_all"}:
        add("const", "1")
        for c in centers:
            for w in widths:
                add(f"gauss_c{c:.2f}_w{w:.2f}", f"np.exp(-((x0-{c:.2f})/{w:.2f})**2)")

    if mode in {"tanh", "mixed_light", "expanded_all"}:
        add("const", "1")
        for c in centers:
            for sharp in [6.0, 10.0, 18.0, 35.0, 60.0]:
                add(f"tanh_c{c:.2f}_s{sharp:.0f}", f"np.tanh({sharp:.1f}*(x0-{c:.2f}))")

    if mode in {"rational", "mixed_light", "expanded_all"}:
        add("const", "1")
        for c in centers:
            for a in [10.0, 20.0, 40.0, 70.0, 120.0, 200.0]:
                add(f"rat_c{c:.2f}_a{a:.0f}", f"1/(1+{a:.1f}*(x0-{c:.2f})**2)")

    if mode in {"localized", "mixed_light", "expanded_all"}:
        add("const", "1")
        for k in range(1, 9):
            for c in centers:
                for w in [0.06, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32]:
                    add(
                        f"locsin{k}_c{c:.2f}_w{w:.2f}",
                        f"np.sin({k}*np.pi*x0)*np.exp(-((x0-{c:.2f})/{w:.2f})**2)",
                    )
                    add(
                        f"loccos{k}_c{c:.2f}_w{w:.2f}",
                        f"np.cos({k}*np.pi*x0)*np.exp(-((x0-{c:.2f})/{w:.2f})**2)",
                    )

    return _dedupe_terms(terms)


FAMILY_MODES = [
    "fourier",
    "poly",
    "fourier_poly",
    "gaussian",
    "bump_fourier",
    "tanh",
    "rational",
    "localized",
    "mixed_light",
]

CANDIDATE_FAMILY_TO_MODE = {
    "fourier_low": "fourier",
    "fourier_high": "fourier",
    "curated_fourier_robin": "fourier",
    "polynomial": "poly",
    "mixed_fourier_poly": "fourier_poly",
    "single_gaussian": "gaussian",
    "multi_gaussian": "gaussian",
    "smooth_step": "tanh",
    "rational": "rational",
    "localized_oscillation": "localized",
    "mixed_bump_fourier": "bump_fourier",
    "mixed_all": "mixed_light",
}


def term_complexity(term: Term) -> float:
    expr = term.expr
    has_trig = "sin" in expr or "cos" in expr
    has_exp = "exp" in expr
    if has_trig and has_exp:
        return 4.0
    if has_exp or "tanh" in expr or "1/(1+" in expr:
        return 2.5
    return 1.0


def build_matrix(terms: list[Term], xs: np.ndarray) -> tuple[np.ndarray, list[Term]]:
    cols: list[np.ndarray] = []
    good: list[Term] = []
    for term in terms:
        try:
            vals = eval_expr(term.expr, xs)
        except Exception:
            continue
        if np.all(np.isfinite(vals)) and np.linalg.norm(vals) > EPS:
            cols.append(np.asarray(vals, dtype=float))
            good.append(term)
    if not cols:
        return np.zeros((len(xs), 0), dtype=float), []
    return np.stack(cols, axis=1), good


def omp_path(
    terms: list[Term],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    max_terms: int,
) -> list[FitCandidate]:
    x_train_mat, good = build_matrix(terms, x_train)
    x_val_mat, _ = build_matrix(good, x_val)
    if x_train_mat.shape[1] == 0:
        return []
    norms = np.linalg.norm(x_train_mat, axis=0)
    mask = norms > EPS
    x_norm = x_train_mat[:, mask] / norms[mask]
    x_train_mat = x_train_mat[:, mask]
    x_val_mat = x_val_mat[:, mask]
    good = [term for term, keep in zip(good, mask) if keep]

    residual = np.asarray(y_train, dtype=float).copy()
    support: list[int] = []
    candidates: list[FitCandidate] = []
    for _ in range(min(max_terms, len(good))):
        corr = np.abs(x_norm.T @ residual)
        if support:
            corr[support] = -np.inf
        next_idx = int(np.argmax(corr))
        if not np.isfinite(corr[next_idx]):
            break
        support.append(next_idx)
        coeffs, *_ = np.linalg.lstsq(x_train_mat[:, support], y_train, rcond=1e-10)
        residual = y_train - x_train_mat[:, support] @ coeffs
        val_pred = x_val_mat[:, support] @ coeffs
        complexity = float(sum(term_complexity(good[i]) for i in support))
        val = nmse(val_pred, y_val)
        candidates.append(
            FitCandidate(
                selected_terms=[good[i] for i in support],
                coeffs=np.asarray(coeffs, dtype=float),
                val_nmse=val,
                complexity=complexity,
                score=math.log(val + EPS),
            )
        )
    return candidates


def best_from_path(path: list[FitCandidate], complexity_lambda: float = 0.0) -> FitCandidate | None:
    if not path:
        return None
    return min(path, key=lambda cand: math.log(cand.val_nmse + EPS) + complexity_lambda * cand.complexity)


def predict_fit(fit: FitCandidate, xs: np.ndarray) -> np.ndarray:
    if not fit.selected_terms:
        return np.zeros_like(xs, dtype=float)
    mat, _ = build_matrix(fit.selected_terms, xs)
    return mat @ fit.coeffs


def prune_by_contribution(fit: FitCandidate, xs: np.ndarray, threshold: float) -> FitCandidate:
    if not fit.selected_terms:
        return fit
    mat, _ = build_matrix(fit.selected_terms, xs)
    contributions = np.abs(fit.coeffs) * np.std(mat, axis=0)
    if float(np.max(contributions)) <= EPS:
        keep = np.arange(len(fit.selected_terms))
    else:
        keep = np.where(contributions >= threshold * float(np.max(contributions)))[0]
    if keep.size == 0:
        keep = np.array([int(np.argmax(contributions))])
    return FitCandidate(
        selected_terms=[fit.selected_terms[int(i)] for i in keep],
        coeffs=fit.coeffs[keep],
        val_nmse=fit.val_nmse,
        complexity=float(sum(term_complexity(fit.selected_terms[int(i)]) for i in keep)),
        score=fit.score,
    )


def _normalize_expr(expr: str) -> str:
    return str(expr).lower().replace("np.", "").replace(" ", "").replace("x0", "x")


def _trig_freqs(kind: str, expr: str) -> set[int]:
    out: set[int] = set()
    text = _normalize_expr(expr)
    pattern = rf"{kind}\((?:([0-9]+(?:\.0+)?)\*)?pi\*x\)"
    for match in re.finditer(pattern, text):
        raw = match.group(1)
        out.add(int(float(raw)) if raw else 1)
    return out


def symbol_set(exprs: str | list[str]) -> set[str]:
    if isinstance(exprs, str):
        exprs = [exprs]
    symbols: set[str] = set()
    for expr in exprs:
        text = _normalize_expr(expr)
        has_exp = "exp(" in text and "x" in text
        local = False
        for k in _trig_freqs("sin", text):
            symbols.add(f"localized_sin_{k}" if has_exp else f"sin_{k}")
            local = local or has_exp
        for k in _trig_freqs("cos", text):
            symbols.add(f"localized_cos_{k}" if has_exp else f"cos_{k}")
            local = local or has_exp
        if has_exp and not local:
            symbols.add("gaussian")
        if "tanh(" in text:
            symbols.add("tanh")
        if re.search(r"1/\(?1\+", text) or "sqrt(" in text or "log(" in text:
            symbols.add("rational")
        for match in re.finditer(r"x(?:\-0\.5)?\)?\*\*([0-9]+)", text):
            symbols.add(f"poly_{int(match.group(1))}")
        if re.search(r"(?<![a-z])x(?![a-z0-9_])", text) and not re.search(r"sin|cos|exp|tanh", text):
            symbols.add("poly_1")
    return symbols


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return float(len(a & b) / len(a | b)) if (a or b) else 0.0


def choose_problems(root: str | Path, scope: str, explicit: list[str] | None) -> list[str]:
    if explicit:
        return adapter.list_strict_v2_problems(root, pilot_problem_ids=explicit)
    if scope == "eight":
        return adapter.PILOT_PROBLEMS
    if scope == "hard":
        return ["WBENCH_STRICT_V2_027", "WBENCH_STRICT_V2_100"]
    return adapter.list_strict_v2_problems(root)


def row_for_fit(
    method: str,
    problem: str,
    root: str | Path,
    fit: FitCandidate,
    xs_dense: np.ndarray,
    true_dense: np.ndarray,
    true_symbols: set[str],
    meta: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pred = predict_fit(fit, xs_dense)
    pred_symbols = symbol_set([term.expr for term in fit.selected_terms])
    gen = meta.get("generation") or {}
    row = {
        "method": method,
        "problem": problem,
        "family": adapter.family_for_problem(problem, root),
        "candidate_family": gen.get("candidate_family"),
        "status": "ok",
        "f_nmse": nmse(pred, true_dense),
        "val_nmse": fit.val_nmse,
        "num_terms": len(fit.selected_terms),
        "complexity": fit.complexity,
        "true_symbols": sorted(true_symbols),
        "pred_symbols": sorted(pred_symbols),
        "symbol_jaccard": jaccard(true_symbols, pred_symbols),
        "exact_symbol_set_match": pred_symbols == true_symbols,
        "selected_exprs": " ; ".join(term.expr for term in fit.selected_terms),
        "coeffs": [float(x) for x in fit.coeffs],
    }
    if extra:
        row.update(extra)
    return row


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for method in sorted({str(row["method"]) for row in rows}):
        sub = [row for row in rows if row.get("method") == method and row.get("status") == "ok"]
        f_nmses = [float(row["f_nmse"]) for row in sub]
        jaccards = [float(row["symbol_jaccard"]) for row in sub]
        terms = [int(row["num_terms"]) for row in sub]
        out.append(
            {
                "method": method,
                "rows": len(sub),
                "mean_f_nmse": float(np.mean(f_nmses)) if f_nmses else None,
                "median_f_nmse": float(np.median(f_nmses)) if f_nmses else None,
                "f_nmse_le_020": int(sum(x <= 0.20 for x in f_nmses)),
                "exact_symbol_set_match": int(sum(bool(row["exact_symbol_set_match"]) for row in sub)),
                "mean_symbol_jaccard": float(np.mean(jaccards)) if jaccards else None,
                "median_symbol_jaccard": float(np.median(jaccards)) if jaccards else None,
                "jaccard_ge_050": int(sum(x >= 0.50 for x in jaccards)),
                "jaccard_ge_080": int(sum(x >= 0.80 for x in jaccards)),
                "mean_num_terms": float(np.mean(terms)) if terms else None,
            }
        )
    return out


def summarize_family(rows: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    method_rows = [row for row in rows if row.get("method") == method and row.get("status") == "ok"]
    for family in sorted({str(row.get("candidate_family")) for row in method_rows}):
        sub = [row for row in method_rows if row.get("candidate_family") == family]
        out.append(
            {
                "method": method,
                "candidate_family": family,
                "rows": len(sub),
                "mean_f_nmse": float(np.mean([float(row["f_nmse"]) for row in sub])),
                "exact_symbol_set_match": int(sum(bool(row["exact_symbol_set_match"]) for row in sub)),
                "mean_symbol_jaccard": float(np.mean([float(row["symbol_jaccard"]) for row in sub])),
            }
        )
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


def report_text(summary: list[dict[str, Any]], family_summary: list[dict[str, Any]], args: argparse.Namespace) -> str:
    lines = [
        "# strict_v2 symbolic recovery hypothesis sweep",
        "",
        f"Created UTC: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"Problem scope: `{args.problem_scope}`",
        "",
        "## Aggregate metrics",
        "",
        "| method | rows | mean f NMSE | median f NMSE | f NMSE <= 0.20 | exact symbol-set | mean symbol Jaccard | median symbol Jaccard | Jaccard >= 0.50 | Jaccard >= 0.80 | mean terms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| {method} | {rows} | {mean_f_nmse:.4g} | {median_f_nmse:.4g} | {f_nmse_le_020} | {exact_symbol_set_match} | {mean_symbol_jaccard:.4g} | {median_symbol_jaccard:.4g} | {jaccard_ge_050} | {jaccard_ge_080} | {mean_num_terms:.3g} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- Clean rows use only SR CSV `x0_t` samples for selection; hidden true formulas are used only for evaluation.",
            "- `oracle_family_gate` is leaky and should be read only as an upper-bound diagnostic.",
            "- Symbol metrics are coarse primitive/frequency overlap, not exact algebraic formula equality.",
            "",
            "## Family diagnostics for selected methods",
            "",
            "| method | candidate family | rows | mean f NMSE | exact symbol-set | mean symbol Jaccard |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in family_summary:
        lines.append(
            "| {method} | {candidate_family} | {rows} | {mean_f_nmse:.4g} | {exact_symbol_set_match} | {mean_symbol_jaccard:.4g} |".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="strict_v2 symbolic recovery hypothesis sweep")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--problem-scope", choices=["eight", "hard", "all"], default="all")
    parser.add_argument("--problems", nargs="*", default=None)
    parser.add_argument("--dense-n", type=int, default=DEFAULT_DENSE_N)
    parser.add_argument("--expanded-max-terms", type=int, default=8)
    parser.add_argument("--legacy-max-terms", type=int, default=5)
    parser.add_argument("--prune-thresholds", type=float, nargs="*", default=[0.20])
    parser.add_argument("--mdl-lambdas", type=float, nargs="*", default=[0.35, 0.75])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.output_dir:
        out_dir = Path(args.output_dir)
        if not out_dir.is_absolute():
            out_dir = adapter.PROJECT_ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=False)
    else:
        out_dir = create_run_dir(run_id=args.run_id) / "symbolic_hypothesis_sweep"
        out_dir.mkdir(parents=True, exist_ok=False)

    problems = choose_problems(args.root, args.problem_scope, args.problems)
    xs_dense = np.linspace(0.0, 1.0, args.dense_n)

    libraries = {"05_legacy": legacy_terms(), "expanded_all": make_terms("expanded_all")}
    libraries.update({mode: make_terms(mode) for mode in FAMILY_MODES})
    library_sizes = {name: len(terms) for name, terms in libraries.items()}
    print(json.dumps({"library_sizes": library_sizes}, indent=2), flush=True)

    rows: list[dict[str, Any]] = []
    family_summary_methods = {"oracle_family_gate"}
    family_summary_methods.update(f"blind_family_mdl_lam{lam:g}" for lam in args.mdl_lambdas)

    started = time.time()
    for idx, problem in enumerate(problems, start=1):
        adapter.validate_solver_trace_contract(problem, args.root)
        meta = adapter.load_problem_meta(problem, args.root)
        generation = meta.get("generation") or {}
        true_dense = adapter.eval_forcing_expr(meta, xs_dense)
        true_symbols = symbol_set(str(generation.get("original_f_expr") or ""))
        train_df, id_df, _ = adapter.load_dataframes(problem, root=args.root)
        x_train = train_df["x0"].to_numpy(dtype=float)
        y_train = train_df["x0_t"].to_numpy(dtype=float)
        x_val = id_df["x0"].to_numpy(dtype=float)
        y_val = id_df["x0_t"].to_numpy(dtype=float)

        legacy_path = omp_path(libraries["05_legacy"], x_train, y_train, x_val, y_val, args.legacy_max_terms)
        legacy_fit = best_from_path(legacy_path, complexity_lambda=0.0)
        if legacy_fit:
            rows.append(row_for_fit(f"train_omp_legacy_max{args.legacy_max_terms}", problem, args.root, legacy_fit, xs_dense, true_dense, true_symbols, meta))

        expanded_path = omp_path(libraries["expanded_all"], x_train, y_train, x_val, y_val, args.expanded_max_terms)
        expanded_fit = best_from_path(expanded_path, complexity_lambda=0.0)
        if expanded_fit:
            rows.append(row_for_fit(f"train_omp_expanded_max{args.expanded_max_terms}", problem, args.root, expanded_fit, xs_dense, true_dense, true_symbols, meta))
            for threshold in args.prune_thresholds:
                pruned = prune_by_contribution(expanded_fit, xs_dense, threshold)
                rows.append(
                    row_for_fit(
                        f"train_omp_expanded_max{args.expanded_max_terms}_prune{threshold:g}",
                        problem,
                        args.root,
                        pruned,
                        xs_dense,
                        true_dense,
                        true_symbols,
                        meta,
                        extra={"prune_threshold": threshold},
                    )
                )

        mode_paths: dict[str, list[FitCandidate]] = {}
        for mode in FAMILY_MODES:
            max_terms = max(args.expanded_max_terms, 10) if mode == "mixed_light" else args.expanded_max_terms
            mode_paths[mode] = omp_path(libraries[mode], x_train, y_train, x_val, y_val, max_terms)

        oracle_mode = CANDIDATE_FAMILY_TO_MODE.get(str(generation.get("candidate_family")))
        if oracle_mode and mode_paths.get(oracle_mode):
            oracle_fit = best_from_path(mode_paths[oracle_mode], complexity_lambda=0.0)
            if oracle_fit:
                rows.append(
                    row_for_fit(
                        "oracle_family_gate",
                        problem,
                        args.root,
                        oracle_fit,
                        xs_dense,
                        true_dense,
                        true_symbols,
                        meta,
                        extra={"selected_mode": oracle_mode, "leaky": True},
                    )
                )

        for lam in args.mdl_lambdas:
            best: tuple[float, str, FitCandidate] | None = None
            for mode, path in mode_paths.items():
                fit = best_from_path(path, complexity_lambda=lam)
                if not fit:
                    continue
                score = math.log(fit.val_nmse + EPS) + lam * fit.complexity
                if best is None or score < best[0]:
                    best = (score, mode, fit)
            if best:
                _, selected_mode, fit = best
                rows.append(
                    row_for_fit(
                        f"blind_family_mdl_lam{lam:g}",
                        problem,
                        args.root,
                        fit,
                        xs_dense,
                        true_dense,
                        true_symbols,
                        meta,
                        extra={
                            "selected_mode": selected_mode,
                            "mode_matches_generator_family": selected_mode == oracle_mode,
                            "mdl_lambda": lam,
                        },
                    )
                )

        if idx % 25 == 0 or idx == len(problems):
            print(f"[symbolic-sweep] {idx}/{len(problems)} elapsed={time.time() - started:.1f}s", flush=True)

    summary = summarize(rows)
    family_summary: list[dict[str, Any]] = []
    for method in sorted(family_summary_methods):
        family_summary.extend(summarize_family(rows, method))

    write_json(out_dir / "rows.json", rows)
    write_json(out_dir / "summary.json", {"args": vars(args), "library_sizes": library_sizes, "summary": summary, "family_summary": family_summary})
    write_csv(out_dir / "rows.csv", rows)
    write_csv(out_dir / "summary.csv", summary)
    write_csv(out_dir / "family_summary.csv", family_summary)
    write_run_config(out_dir, method="symbolic_hypothesis_sweep", root=args.root, model="non_llm_sparse_regression", problems=problems, extra={"library_sizes": library_sizes})
    (out_dir / "REPORT.md").write_text(report_text(summary, family_summary, args), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "summary": summary}, indent=2), flush=True)
    return {"out_dir": str(out_dir), "summary": summary}


if __name__ == "__main__":
    main()
