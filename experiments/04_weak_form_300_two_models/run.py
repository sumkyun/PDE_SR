#!/usr/bin/env python3
"""Weak-form LLM term-selection benchmark over vetted WBENCH wave data.

Pipeline per problem/model:
  1. Build a weak-form dictionary fit from ID data only.
  2. Show each model the top dictionary terms and ask it to select <=5 term IDs.
  3. Refit the selected terms by weak-form least squares on ID data.
  4. Evaluate the final discovered f,g on ID and OOD raw grids by forward NMSE,
     plus direct f(x) error against metadata for diagnostics.

Outputs are resumable under experiments/04_weak_form_300_two_models/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT2_ROOT = PROJECT_ROOT / "experiments" / "2"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXPERIMENT2_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT2_ROOT))
os.chdir(PROJECT_ROOT)

from data_loader import load_raw_grids  # noqa: E402
from experiment_utils import (  # noqa: E402
    eval_forcing_expr,
    gt_g_from_meta,
    load_problem_meta,
    pde_params_from_meta,
    time_derivative_field,
)
import eval_report  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = OUT_DIR / "results"
CACHE_DIR = OUT_DIR / "llm_cache"
SUMMARY_CSV = OUT_DIR / "summary.csv"
SUMMARY_JSON = OUT_DIR / "summary.json"
REPORT_MD = OUT_DIR / "REPORT.md"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_MODELS = [
    "google/gemini-2.5-flash-lite",
    "openai/gpt-4o-mini",
]
MODEL_ALIASES = {
    "google/gemini-2.5-flash-lite": "gemini_flash_lite",
    "openai/gpt-4o-mini": "gpt",
}

SAFE_GLOBALS = {"__builtins__": {}}
SAFE_FUNCS = {
    "np": np,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "tanh": np.tanh,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "log": np.log,
    "pi": math.pi,
}


@dataclass(frozen=True)
class Term:
    term_id: str
    expr: str
    family: str


def model_alias(model: str) -> str:
    return MODEL_ALIASES.get(model, re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_").lower())


def load_key() -> str | None:
    env = dotenv_values(PROJECT_ROOT / ".env")
    return os.environ.get("OPENROUTER_API_KEY") or env.get("OPENROUTER_API_KEY") or env.get("KEY")


def term_library() -> list[Term]:
    terms: list[tuple[str, str]] = []
    # Fourier modes.
    for k in range(1, 9):
        terms.append((f"sin{k}", f"np.sin({k}*np.pi*x0)"))
        terms.append((f"cos{k}", f"np.cos({k}*np.pi*x0)"))
    # Polynomial / low-order shape terms.
    terms.extend([
        ("const", "1"),
        ("x", "x0"),
        ("x2", "x0**2"),
        ("x3", "x0**3"),
        ("x4", "x0**4"),
        ("center", "x0-0.5"),
        ("center2", "(x0-0.5)**2"),
        ("center3", "(x0-0.5)**3"),
    ])
    # Smooth bumps, steps, rational localized shapes.
    centers = [0.15, 0.30, 0.50, 0.70, 0.85]
    widths = [0.055, 0.12, 0.22]
    for c in centers:
        for w in widths:
            terms.append((f"gauss_c{c:.2f}_w{w:.3f}", f"np.exp(-((x0-{c})/{w})**2)"))
    for c in centers:
        for sharp in [8.0, 18.0, 35.0]:
            terms.append((f"tanh_c{c:.2f}_s{sharp:.0f}", f"np.tanh({sharp}*(x0-{c}))"))
    for c in centers:
        for a in [20.0, 70.0, 160.0]:
            terms.append((f"rat_c{c:.2f}_a{a:.0f}", f"1/(1+{a}*(x0-{c})**2)"))
    # Localized oscillations.
    for k in [2, 3, 5, 7]:
        for c in [0.25, 0.50, 0.75]:
            terms.append((f"locsin{k}_c{c:.2f}", f"np.sin({k}*np.pi*x0)*np.exp(-((x0-{c})/0.18)**2)"))
            terms.append((f"loccos{k}_c{c:.2f}", f"np.cos({k}*np.pi*x0)*np.exp(-((x0-{c})/0.18)**2)"))
    return [Term(f"T{i:03d}", expr, fam) for i, (fam, expr) in enumerate(terms, start=1)]


TERMS = term_library()
TERM_BY_ID = {t.term_id: t for t in TERMS}


def eval_expr(expr: str, xs: np.ndarray) -> np.ndarray:
    x0 = np.asarray(xs, dtype=float)
    local = {**SAFE_FUNCS, "x0": x0}
    value = eval(expr, SAFE_GLOBALS, local)
    arr = np.asarray(value, dtype=float)
    if arr.shape == ():
        arr = np.full_like(x0, float(arr))
    if arr.shape != x0.shape:
        raise ValueError(f"term {expr!r} produced shape {arr.shape}, expected {x0.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"term {expr!r} produced non-finite values")
    return arr


def ux_left(u_row: np.ndarray, dx: float) -> float:
    return float((-3.0 * u_row[0] + 4.0 * u_row[1] - u_row[2]) / (2.0 * dx))


def ux_right(u_row: np.ndarray, dx: float) -> float:
    return float((3.0 * u_row[-1] - 4.0 * u_row[-2] + u_row[-3]) / (2.0 * dx))


def weak_rhs_and_gram(ts, xs, U, params: dict[str, Any], terms: list[Term]):
    xs = np.asarray(xs, dtype=float)
    U = np.asarray(U, dtype=float)
    dx = float(xs[1] - xs[0])
    dt = float(ts[1] - ts[0])
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    gamma = float(params["gamma"])
    time_term = time_derivative_field(U, dt, str(params["equation_kind"]))
    Uint = U[1:-1, :]
    n_int = Uint.shape[0]

    basis = np.stack([eval_expr(t.expr, xs) for t in terms], axis=0)
    # Test functions are the same as candidate basis terms. Numerical derivatives
    # make the weak form usable for non-Fourier smooth terms.
    first = np.gradient(basis, dx, axis=1, edge_order=2)
    second = np.gradient(first, dx, axis=1, edge_order=2)

    gram = np.empty((len(terms), len(terms)), dtype=float)
    for m in range(len(terms)):
        for j in range(len(terms)):
            gram[m, j] = np.trapezoid(basis[j] * basis[m], xs)

    rhs = np.zeros(len(terms), dtype=float)
    for i in range(n_int):
        u_row = Uint[i]
        time_row = time_term[i]
        uxl = ux_left(u_row, dx)
        uxr = ux_right(u_row, dx)
        for m in range(len(terms)):
            phi = basis[m]
            dphi = first[m]
            ddphi = second[m]
            int_time_phi = np.trapezoid(time_row * phi, xs)
            int_u_phi = np.trapezoid(u_row * phi, xs)
            boundary = (uxr * phi[-1] - u_row[-1] * dphi[-1]) - (uxl * phi[0] - u_row[0] * dphi[0])
            int_uxx_phi = boundary + np.trapezoid(u_row * ddphi, xs)
            rhs[m] += (int_time_phi - alpha * int_uxx_phi - beta * int_u_phi) / gamma
    rhs /= max(1, n_int)
    return rhs, gram, basis


def recover_g(ts, xs, U, params: dict[str, Any]) -> float:
    dx = float(xs[1] - xs[0])
    s_left = float(params.get("s_left", params.get("s", 1.0)))
    s_right = float(params.get("s_right", params.get("s", 1.0)))
    lam_left = float(params.get("lambda_left", params.get("lam", 1.0)))
    lam_right = float(params.get("lambda_right", params.get("lam", 1.0)))
    vals = []
    for u_row in np.asarray(U, dtype=float)[1:-1]:
        vals.append(s_left * ux_left(u_row, dx) + lam_left * u_row[0])
        vals.append(s_right * ux_right(u_row, dx) + lam_right * u_row[-1])
    return float(np.mean(vals))


def fit_terms(problem: str, terms: list[Term]) -> dict[str, Any]:
    meta = load_problem_meta(problem)
    params = pde_params_from_meta(meta)
    raw = load_raw_grids(problem)
    ts, xs, U = raw["in_dist"]
    rhs, gram, _ = weak_rhs_and_gram(ts, xs, U, params, terms)
    coeffs, *_ = np.linalg.lstsq(gram, rhs, rcond=1e-10)
    pred_moments = gram @ coeffs
    denom = float(np.linalg.norm(rhs))
    weak_rel_residual = None if denom == 0 else float(np.linalg.norm(pred_moments - rhs) / denom)
    g = recover_g(ts, xs, U, params)
    return {
        "problem": problem,
        "terms": [{"term_id": t.term_id, "expr": t.expr, "family": t.family} for t in terms],
        "coeffs": [float(c) for c in coeffs],
        "g": g,
        "gt_g": gt_g_from_meta(meta),
        "weak_rel_residual": weak_rel_residual,
    }


def rank_terms(problem: str, top_k: int = 24) -> dict[str, Any]:
    fit = fit_terms(problem, TERMS)
    coeffs = np.asarray(fit["coeffs"], dtype=float)
    raw = load_raw_grids(problem)
    xs = raw["in_dist"][1]
    scales = []
    for t in TERMS:
        vals = eval_expr(t.expr, xs)
        scales.append(float(np.std(vals)) if np.std(vals) > 1e-12 else float(np.sqrt(np.mean(vals * vals))))
    contribution = np.abs(coeffs) * np.asarray(scales)
    order = np.argsort(-contribution)
    ranked = []
    for idx in order[:top_k]:
        t = TERMS[int(idx)]
        ranked.append({
            "term_id": t.term_id,
            "expr": t.expr,
            "family": t.family,
            "weak_coeff_full_dict": float(coeffs[int(idx)]),
            "contribution": float(contribution[int(idx)]),
        })
    return {"problem": problem, "ranked_terms": ranked, "full_dict_fit": fit}


def nmse(pred: np.ndarray, obs: np.ndarray) -> float | None:
    pred = np.asarray(pred, dtype=float)
    obs = np.asarray(obs, dtype=float)
    denom = float(np.sum(obs * obs))
    if denom == 0:
        return None
    return float(np.sum((pred - obs) ** 2) / denom)


def evaluate_fit(problem: str, model: str, selected_terms: list[Term], selection_source: str, model_reasoning: str, rank_info: dict[str, Any], elapsed_llm: float | None) -> dict[str, Any]:
    meta = load_problem_meta(problem)
    params = pde_params_from_meta(meta)
    raw = load_raw_grids(problem)
    fit = fit_terms(problem, selected_terms)
    coeffs = np.asarray(fit["coeffs"], dtype=float)

    def f_on(xs):
        out = np.zeros_like(np.asarray(xs, dtype=float), dtype=float)
        for c, t in zip(coeffs, selected_terms):
            out += float(c) * eval_expr(t.expr, xs)
        return out

    f_id = f_on(raw["in_dist"][1])
    f_ood = f_on(raw["ood"][1])
    gt_id = eval_forcing_expr(meta, raw["in_dist"][1])
    gt_ood = eval_forcing_expr(meta, raw["ood"][1])
    id_forward = eval_report.compute_ood_nmse(f_id, fit["g"], raw["in_dist"], params)
    ood_forward = eval_report.compute_ood_nmse(f_ood, fit["g"], raw["ood"], params)
    return {
        "problem": problem,
        "model": model,
        "model_alias": model_alias(model),
        "selection_source": selection_source,
        "model_reasoning": model_reasoning,
        "elapsed_llm_sec": elapsed_llm,
        "equation_kind": params["equation_kind"],
        "selected_terms": fit["terms"],
        "coeffs": fit["coeffs"],
        "g": fit["g"],
        "gt_g": fit["gt_g"],
        "g_abs_error": abs(fit["g"] - fit["gt_g"]),
        "weak_rel_residual": fit["weak_rel_residual"],
        "f_nmse_id": nmse(f_id, gt_id),
        "f_nmse_ood": nmse(f_ood, gt_ood),
        "f_rmse_id": float(np.sqrt(np.mean((f_id - gt_id) ** 2))),
        "f_rmse_ood": float(np.sqrt(np.mean((f_ood - gt_ood) ** 2))),
        "forward_nmse_id": id_forward,
        "forward_nmse_ood": ood_forward,
        "top_ranked_terms": rank_info["ranked_terms"],
    }


def build_prompt(batch: list[dict[str, Any]]) -> str:
    lines = [
        "You are selecting sparse forcing terms for a 1D forced wave PDE benchmark.",
        "Use ONLY the provided term_id values. Do not invent new terms.",
        "The listed terms are ranked by ID-data weak-form evidence. Pick 1 to 5 term_ids per problem that best explain f(x0).",
        "Prefer compact accurate combinations: include localized/step/polynomial terms when evidence suggests them, not only Fourier.",
        "Return ONLY valid JSON with this schema:",
        '{"problems":[{"problem":"WBENCH_...","selected_term_ids":["T001"],"reasoning":"short"}]}',
        "",
    ]
    for item in batch:
        lines.append(f"Problem {item['problem']} top weak-form term evidence:")
        for term in item["ranked_terms"]:
            lines.append(
                f"  {term['term_id']}: {term['expr']} | coeff={term['weak_coeff_full_dict']:.6g} | contribution={term['contribution']:.6g} | family={term['family']}"
            )
        lines.append("")
    return "\n".join(lines)


def extract_json(text: str) -> Any:
    text = str(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in response")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start:i+1])
    raise ValueError("unbalanced JSON response")


def call_openrouter(model: str, prompt: str, api_key: str, timeout: int = 180) -> tuple[dict[str, Any], str]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a numerical PDE symbolic regression assistant. Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 2400,
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://local.pdesr",
            "X-Title": "PDESR weak-form benchmark",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    content = data["choices"][0]["message"].get("content", "")
    return extract_json(content), raw


def cache_path(model: str, problems: list[str]) -> Path:
    joined = "__".join(problems)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", joined)[:180]
    return CACHE_DIR / model_alias(model) / f"{safe}.json"


def select_with_model(model: str, batch: list[dict[str, Any]], api_key: str | None, force: bool, timeout: int) -> dict[str, dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    problems = [b["problem"] for b in batch]
    cp = cache_path(model, problems)
    cp.parent.mkdir(parents=True, exist_ok=True)
    if cp.exists() and not force:
        cached = json.loads(cp.read_text(encoding="utf-8"))
        return {x["problem"]: x for x in cached["selections"]}
    started = time.time()
    selections: list[dict[str, Any]] = []
    raw_response = None
    error = None
    if api_key:
        try:
            parsed, raw_response = call_openrouter(model, build_prompt(batch), api_key, timeout=timeout)
            by_problem = {str(x.get("problem")): x for x in parsed.get("problems", []) if isinstance(x, dict)}
            for item in batch:
                rec = by_problem.get(item["problem"], {})
                ids = [str(x) for x in rec.get("selected_term_ids", []) if str(x) in TERM_BY_ID]
                # Preserve order and cap at 5.
                ids = list(dict.fromkeys(ids))[:5]
                if not ids:
                    ids = [t["term_id"] for t in item["ranked_terms"][:5]]
                    source = "fallback_top5_after_empty_model_selection"
                else:
                    source = "model"
                selections.append({
                    "problem": item["problem"],
                    "selected_term_ids": ids,
                    "reasoning": str(rec.get("reasoning", "")),
                    "selection_source": source,
                    "elapsed_llm_sec": time.time() - started,
                })
        except Exception as exc:
            error = repr(exc)
            traceback.print_exc()
    if not selections:
        for item in batch:
            selections.append({
                "problem": item["problem"],
                "selected_term_ids": [t["term_id"] for t in item["ranked_terms"][:5]],
                "reasoning": f"LLM unavailable; deterministic top-5 weak-form fallback. error={error}",
                "selection_source": "fallback_top5_llm_error",
                "elapsed_llm_sec": time.time() - started,
            })
    cp.write_text(json.dumps({
        "model": model,
        "problems": problems,
        "error": error,
        "raw_response": raw_response,
        "selections": selections,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {x["problem"]: x for x in selections}


def load_problems(limit: int | None, offset: int, problem_glob: str | None) -> list[str]:
    accepted_path = PROJECT_ROOT / "data" / "benchmarks" / "wave" / "accepted.json"
    accepted = json.loads(accepted_path.read_text(encoding="utf-8"))["accepted"]
    problems = [r["problem"] for r in accepted]
    if problem_glob:
        import fnmatch
        problems = [p for p in problems if fnmatch.fnmatch(p, problem_glob)]
    if offset:
        problems = problems[offset:]
    if limit is not None:
        problems = problems[:limit]
    return problems


def write_summaries(results: list[dict[str, Any]], args: argparse.Namespace) -> None:
    rows = []
    for r in results:
        rows.append({
            "problem": r["problem"],
            "model": r["model"],
            "model_alias": r["model_alias"],
            "selection_source": r["selection_source"],
            "num_terms": len(r["selected_terms"]),
            "weak_rel_residual": r["weak_rel_residual"],
            "g": r["g"],
            "gt_g": r["gt_g"],
            "g_abs_error": r["g_abs_error"],
            "f_nmse_id": r["f_nmse_id"],
            "f_nmse_ood": r["f_nmse_ood"],
            "f_rmse_id": r["f_rmse_id"],
            "f_rmse_ood": r["f_rmse_ood"],
            "forward_nmse_id": (r["forward_nmse_id"] or {}).get("nmse_ood"),
            "forward_nmse_id_final_t": (r["forward_nmse_id"] or {}).get("nmse_final_t"),
            "forward_nmse_ood": (r["forward_nmse_ood"] or {}).get("nmse_ood"),
            "forward_nmse_ood_final_t": (r["forward_nmse_ood"] or {}).get("nmse_final_t"),
            "selected_exprs": " ; ".join(t["expr"] for t in r["selected_terms"]),
        })
    if rows:
        with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
    grouped = {}
    for r in rows:
        grouped.setdefault(r["model_alias"], []).append(r)
    source_counts: dict[str, dict[str, int]] = {}
    total_source_counts: dict[str, int] = {}
    for r in rows:
        alias = r["model_alias"]
        source = r["selection_source"]
        source_counts.setdefault(alias, {})
        source_counts[alias][source] = source_counts[alias].get(source, 0) + 1
        total_source_counts[source] = total_source_counts.get(source, 0) + 1
    agg = {}
    for alias, rs in grouped.items():
        agg[alias] = {}
        for key in ["weak_rel_residual", "g_abs_error", "f_nmse_ood", "f_rmse_ood", "forward_nmse_ood", "forward_nmse_ood_final_t"]:
            vals = np.asarray([float(x[key]) for x in rs if x.get(key) not in (None, "") and np.isfinite(float(x[key]))], dtype=float)
            if vals.size:
                agg[alias][key] = {
                    "count": int(vals.size),
                    "median": float(np.median(vals)),
                    "mean": float(np.mean(vals)),
                    "p90": float(np.quantile(vals, 0.90)),
                    "max": float(np.max(vals)),
                }
    summary = {
        "args": vars(args),
        "result_count": len(results),
        "row_count": len(rows),
        "models": args.models,
        "selection_source_counts": total_source_counts,
        "selection_source_counts_by_model": source_counts,
        "aggregate": agg,
        "summary_csv": str(SUMMARY_CSV),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Weak-form 300 WBENCH two-model report",
        "",
        f"Generated rows: {len(rows)}",
        f"Models: {', '.join(args.models)}",
        "",
        "## Aggregate OOD metrics",
        "",
        "| model | n | median forward OOD NMSE | mean forward OOD NMSE | median f OOD NMSE | median |g-g*| |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for alias, metrics in agg.items():
        fwd = metrics.get("forward_nmse_ood", {})
        fn = metrics.get("f_nmse_ood", {})
        ge = metrics.get("g_abs_error", {})
        lines.append(
            f"| {alias} | {fwd.get('count', 0)} | {fwd.get('median', float('nan')):.6e} | {fwd.get('mean', float('nan')):.6e} | {fn.get('median', float('nan')):.6e} | {ge.get('median', float('nan')):.6e} |"
        )
    lines.extend([
        "",
        "## Selection source counts",
        "",
        "| model | source | rows |",
        "|---|---|---:|",
    ])
    for alias in sorted(source_counts):
        for source, count in sorted(source_counts[alias].items()):
            lines.append(f"| {alias} | {source} | {count} |")
    lines.extend([
        "",
        "## Method",
        "Each model receives only ID-data weak-form term evidence (top ranked dictionary terms), selects <=5 term IDs, then those terms are refit by weak-form least squares on ID data. Final f,g are evaluated on OOD raw grids with `eval_report.compute_ood_nmse`.",
        "",
        "Rows with `selection_source` other than `model` used the deterministic top-ranked weak-form fallback because the provider returned unparsable/empty JSON for that batch; these rows remain in the summary with their source marked explicitly.",
        "",
        "## Files",
        f"- CSV: `{SUMMARY_CSV}`",
        f"- JSON: `{SUMMARY_JSON}`",
        f"- Per-problem results: `{RESULTS_DIR}`",
    ])
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Weak-form WBENCH LLM term-selection experiment")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--problem-glob", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--top-k", type=int, default=24)
    p.add_argument("--force-llm", action="store_true")
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--skip-existing", action="store_true", default=True)
    return p.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    api_key = load_key()
    problems = load_problems(args.limit, args.offset, args.problem_glob)
    print(f"problems={len(problems)} models={args.models} api_key_present={bool(api_key)}")

    rank_cache: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for start in range(0, len(problems), args.batch_size):
        batch_problems = problems[start:start + args.batch_size]
        batch_rank = []
        for problem in batch_problems:
            print(f"[rank] {problem}", flush=True)
            info = rank_terms(problem, top_k=args.top_k)
            rank_cache[problem] = info
            batch_rank.append(info)
        for model in args.models:
            alias = model_alias(model)
            print(f"[llm] model={model} batch={batch_problems}", flush=True)
            selections = select_with_model(model, batch_rank, api_key, force=args.force_llm, timeout=args.timeout)
            for problem in batch_problems:
                result_path = RESULTS_DIR / alias / f"{problem}.json"
                result_path.parent.mkdir(parents=True, exist_ok=True)
                if args.skip_existing and result_path.exists() and not args.force_llm:
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                    results.append(result)
                    continue
                sel = selections[problem]
                selected_terms = [TERM_BY_ID[x] for x in sel["selected_term_ids"] if x in TERM_BY_ID]
                print(f"[eval] {alias} {problem} terms={sel['selected_term_ids']}", flush=True)
                result = evaluate_fit(
                    problem=problem,
                    model=model,
                    selected_terms=selected_terms,
                    selection_source=sel["selection_source"],
                    model_reasoning=sel.get("reasoning", ""),
                    rank_info=rank_cache[problem],
                    elapsed_llm=sel.get("elapsed_llm_sec"),
                )
                result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                results.append(result)
        write_summaries(results, args)
    write_summaries(results, args)
    print(f"SUMMARY_CSV={SUMMARY_CSV}")
    print(f"SUMMARY_JSON={SUMMARY_JSON}")
    print(f"REPORT_MD={REPORT_MD}")


if __name__ == "__main__":
    main()
