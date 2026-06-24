#!/usr/bin/env python3
"""Weak-form term-selection pilot over strict_v2 heat/wave data."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import traceback
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import eval_report  # noqa: E402
try:
    from . import strict_v2_adapter as adapter  # type: ignore[import-not-found]
    from .pilot_utils import (  # type: ignore[import-not-found]
    count_status,
    create_run_dir,
    enforce_only_model,
    load_key,
    safe_model_alias,
    write_json,
    write_run_config,
)
    from .strict_v2_terms import extract_json_object  # type: ignore[import-not-found]
except ImportError:  # direct script/sibling import
    import strict_v2_adapter as adapter  # type: ignore[import-not-found]
    from pilot_utils import (
        create_run_dir,
        load_key,
        safe_model_alias,
        write_json,
        write_run_config,
    )
    from strict_v2_terms import extract_json_object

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
    return safe_model_alias(model)


def term_library() -> list[Term]:
    terms: list[tuple[str, str]] = []
    for k in range(1, 9):
        terms.append((f"sin{k}", f"np.sin({k}*np.pi*x0)"))
        terms.append((f"cos{k}", f"np.cos({k}*np.pi*x0)"))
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
    for k in [2, 3, 5, 7]:
        for c in [0.25, 0.50, 0.75]:
            terms.append((f"locsin{k}_c{c:.2f}", f"np.sin({k}*np.pi*x0)*np.exp(-((x0-{c})/0.18)**2)"))
            terms.append((f"loccos{k}_c{c:.2f}", f"np.cos({k}*np.pi*x0)*np.exp(-((x0-{c})/0.18)**2)"))
    return [Term(f"T{i:03d}", expr, fam) for i, (fam, expr) in enumerate(terms, start=1)]


TERMS = term_library()
TERM_BY_ID = {t.term_id: t for t in TERMS}


def eval_expr(expr: str, xs: np.ndarray) -> np.ndarray:
    x0 = np.asarray(xs, dtype=float)
    arr = np.asarray(eval(expr, SAFE_GLOBALS, {**SAFE_FUNCS, "x0": x0}), dtype=float)
    if arr.shape == ():
        arr = np.full_like(x0, float(arr))
    if arr.shape != x0.shape:
        raise ValueError(f"term {expr!r} produced {arr.shape}, expected {x0.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"term {expr!r} produced non-finite values")
    return arr


def ux_left(u_row: np.ndarray, dx: float) -> float:
    return float((-3.0 * u_row[0] + 4.0 * u_row[1] - u_row[2]) / (2.0 * dx))


def ux_right(u_row: np.ndarray, dx: float) -> float:
    return float((3.0 * u_row[-1] - 4.0 * u_row[-2] + u_row[-3]) / (2.0 * dx))


def time_derivative_field(u: np.ndarray, dt: float, kind: str) -> np.ndarray:
    if kind == "wave":
        return (u[2:, :] - 2.0 * u[1:-1, :] + u[:-2, :]) / (dt * dt)
    return (u[2:, :] - u[:-2, :]) / (2.0 * dt)


def weak_rhs_and_gram(ts, xs, u, params: dict[str, Any], terms: list[Term]):
    xs = np.asarray(xs, dtype=float)
    u = np.asarray(u, dtype=float)
    dx = float(xs[1] - xs[0])
    dt = float(ts[1] - ts[0])
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    gamma = float(params["gamma"])
    time_term = time_derivative_field(u, dt, str(params["equation_kind"]))
    uint = u[1:-1, :]
    basis = np.stack([eval_expr(t.expr, xs) for t in terms], axis=0)
    first = np.gradient(basis, dx, axis=1, edge_order=2)
    second = np.gradient(first, dx, axis=1, edge_order=2)
    gram = np.empty((len(terms), len(terms)), dtype=float)
    for m in range(len(terms)):
        for j in range(len(terms)):
            gram[m, j] = np.trapezoid(basis[j] * basis[m], xs)
    rhs = np.zeros(len(terms), dtype=float)
    for i, u_row in enumerate(uint):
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
    rhs /= max(1, uint.shape[0])
    return rhs, gram, basis


def recover_g(ts, xs, u, params: dict[str, Any]) -> float:
    dx = float(xs[1] - xs[0])
    s_left = float(params.get("s_left", params.get("s", 1.0)))
    s_right = float(params.get("s_right", params.get("s", 1.0)))
    lam_left = float(params.get("lambda_left", params.get("lam", 1.0)))
    lam_right = float(params.get("lambda_right", params.get("lam", 1.0)))
    vals = []
    for u_row in np.asarray(u, dtype=float)[1:-1]:
        vals.append(s_left * ux_left(u_row, dx) + lam_left * u_row[0])
        vals.append(s_right * ux_right(u_row, dx) + lam_right * u_row[-1])
    return float(np.mean(vals))


def fit_terms(problem: str, terms: list[Term], root: str | Path) -> dict[str, Any]:
    meta = adapter.load_problem_meta(problem, root)
    params = adapter.pde_params_from_meta(meta)
    raw = adapter.load_raw_grids(problem, root)
    ts, xs, u = raw["in_dist"]
    rhs, gram, _ = weak_rhs_and_gram(ts, xs, u, params, terms)
    coeffs, *_ = np.linalg.lstsq(gram, rhs, rcond=1e-10)
    pred = gram @ coeffs
    denom = float(np.linalg.norm(rhs))
    g = recover_g(ts, xs, u, params)
    return {
        "problem": problem,
        "terms": [{"term_id": t.term_id, "expr": t.expr, "family": t.family} for t in terms],
        "coeffs": [float(c) for c in coeffs],
        "g": g,
        "gt_g": adapter.gt_g_from_meta(meta),
        "weak_rel_residual": None if denom == 0 else float(np.linalg.norm(pred - rhs) / denom),
    }


def rank_terms(problem: str, root: str | Path, top_k: int = 24) -> dict[str, Any]:
    fit = fit_terms(problem, TERMS, root)
    coeffs = np.asarray(fit["coeffs"], dtype=float)
    raw = adapter.load_raw_grids(problem, root)
    xs = raw["in_dist"][1]
    scales = []
    for t in TERMS:
        vals = eval_expr(t.expr, xs)
        std = float(np.std(vals))
        scales.append(std if std > 1e-12 else float(np.sqrt(np.mean(vals * vals))))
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
    return None if denom == 0 else float(np.sum((pred - obs) ** 2) / denom)


def evaluate_fit(problem: str, model: str, selected_terms: list[Term], selection_source: str, model_reasoning: str, rank_info: dict[str, Any], elapsed_llm: float | None, root: str | Path, forward_eval: bool) -> dict[str, Any]:
    meta = adapter.load_problem_meta(problem, root)
    params = adapter.pde_params_from_meta(meta)
    raw = adapter.load_raw_grids(problem, root)
    fit = fit_terms(problem, selected_terms, root)
    coeffs = np.asarray(fit["coeffs"], dtype=float)

    def f_on(xs):
        out = np.zeros_like(np.asarray(xs, dtype=float), dtype=float)
        for c, t in zip(coeffs, selected_terms):
            out += float(c) * eval_expr(t.expr, xs)
        return out

    f_id = f_on(raw["in_dist"][1])
    f_ood = f_on(raw["ood"][1])
    gt_id = adapter.eval_forcing_expr(meta, raw["in_dist"][1])
    gt_ood = adapter.eval_forcing_expr(meta, raw["ood"][1])
    id_forward = eval_report.compute_ood_nmse(f_id, fit["g"], raw["in_dist"], params) if forward_eval else None
    ood_forward = eval_report.compute_ood_nmse(f_ood, fit["g"], raw["ood"], params) if forward_eval else None
    llm_success = selection_source == "model"
    return {
        "method": "weak_form",
        "problem": problem,
        "family": adapter.family_for_problem(problem, root),
        "model": model,
        "model_alias": model_alias(model),
        "selection_source": selection_source,
        "status": "llm_success" if llm_success else selection_source,
        "llm_success": llm_success,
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
        "strict_v2_generation": (meta.get("generation") or {}),
    }


def build_prompt(batch: list[dict[str, Any]]) -> str:
    lines = [
        "You are selecting sparse forcing terms for a strict_v2 1D forced heat/wave PDE benchmark.",
        "Use ONLY the provided term_id values. Do not invent new terms.",
        "The listed terms are ranked by ID-data weak-form evidence. Pick 1 to 5 term_ids per problem that best explain f(x0).",
        "Return ONLY valid JSON with this schema:",
        '{"problems":[{"problem":"HBENCH_STRICT_V2_...","selected_term_ids":["T001"],"reasoning":"short"}]}',
        "",
    ]
    for item in batch:
        lines.append(f"Problem {item['problem']} top weak-form term evidence:")
        for term in item["ranked_terms"]:
            lines.append(f"  {term['term_id']}: {term['expr']} | coeff={term['weak_coeff_full_dict']:.6g} | contribution={term['contribution']:.6g} | family={term['family']}")
        lines.append("")
    return "\n".join(lines)


def call_openrouter(model: str, prompt: str, api_key: str, timeout: int) -> tuple[dict[str, Any], str]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a numerical PDE symbolic-regression assistant. Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 2400,
    }
    req = urllib.request.Request(
        adapter.OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://local.pdesr",
            "X-Title": "PDESR strict_v2 weak-form pilot",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    content = data["choices"][0]["message"].get("content", "")
    return extract_json_object(content), raw


def select_with_model(model: str, batch: list[dict[str, Any]], api_key: str | None, output_dir: Path, timeout: int) -> dict[str, dict[str, Any]]:
    problems = [b["problem"] for b in batch]
    started = time.time()
    raw_response = None
    error = None
    source = "credential_blocked_fallback_top5" if not api_key else "fallback_top5_llm_error"
    selections: list[dict[str, Any]] = []
    if api_key:
        try:
            parsed, raw_response = call_openrouter(model, build_prompt(batch), api_key, timeout)
            by_problem = {str(x.get("problem")): x for x in parsed.get("problems", []) if isinstance(x, dict)}
            for item in batch:
                rec = by_problem.get(item["problem"], {})
                ids = [str(x) for x in rec.get("selected_term_ids", []) if str(x) in TERM_BY_ID]
                ids = list(dict.fromkeys(ids))[:5]
                if ids:
                    sel_source = "model"
                else:
                    ids = [t["term_id"] for t in item["ranked_terms"][:5]]
                    sel_source = "fallback_top5_after_empty_model_selection"
                selections.append({
                    "problem": item["problem"],
                    "selected_term_ids": ids,
                    "reasoning": str(rec.get("reasoning", "")),
                    "selection_source": sel_source,
                    "elapsed_llm_sec": time.time() - started,
                })
        except Exception as exc:
            error = repr(exc)
            source = "parse_error_fallback_top5" if raw_response else "fallback_top5_llm_error"
            traceback.print_exc()
    if not selections:
        for item in batch:
            selections.append({
                "problem": item["problem"],
                "selected_term_ids": [t["term_id"] for t in item["ranked_terms"][:5]],
                "reasoning": f"Deterministic top-5 fallback. error={error}",
                "selection_source": source,
                "elapsed_llm_sec": time.time() - started,
            })
    cache_path = output_dir / "llm_cache" / model_alias(model) / ("__".join(problems)[:160] + ".json")
    write_json(cache_path, {"model": model, "problems": problems, "error": error, "raw_response": raw_response, "selections": selections})
    return {x["problem"]: x for x in selections}


def write_summaries(output_dir: Path, results: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    summary_csv = output_dir / "summary.csv"
    rows = []
    for r in results:
        rows.append({
            "problem": r["problem"],
            "family": r["family"],
            "model": r["model"],
            "selection_source": r["selection_source"],
            "llm_success": r["llm_success"],
            "num_terms": len(r["selected_terms"]),
            "weak_rel_residual": r["weak_rel_residual"],
            "g_abs_error": r["g_abs_error"],
            "f_nmse_ood": r["f_nmse_ood"],
            "f_rmse_ood": r["f_rmse_ood"],
            "forward_nmse_ood": (r["forward_nmse_ood"] or {}).get("nmse_ood") if r.get("forward_nmse_ood") else None,
            "selected_exprs": " ; ".join(t["expr"] for t in r["selected_terms"]),
        })
    if rows:
        with summary_csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
    summary = {
        "method": "weak_form",
        "args": vars(args),
        "model": adapter.DEFAULT_MODEL,
        "result_count": len(results),
        "status_counts": count_status(results),
        "summary_csv": str(summary_csv),
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description="strict_v2 weak-form Gemini Flash Lite pilot")
    p.add_argument("--root", default="data/benchmarks/strict_v2")
    p.add_argument("--model", default=adapter.DEFAULT_MODEL)
    p.add_argument("--output-dir", default=None, help="Existing pilot run dir; weak_form subdir will be created")
    p.add_argument("--run-id", default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--top-k", type=int, default=24)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--forward-eval", action="store_true", help="Run expensive forward NMSE solves")
    p.add_argument("--problems", nargs="*", default=adapter.PILOT_PROBLEMS)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    enforce_only_model([args.model])
    if args.output_dir:
        run_dir = Path(args.output_dir)
        if not run_dir.is_absolute():
            run_dir = adapter.PROJECT_ROOT / run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = create_run_dir(run_id=args.run_id)
    output_dir = run_dir / "weak_form"
    output_dir.mkdir(parents=True, exist_ok=False)
    problems = adapter.list_strict_v2_problems(args.root, pilot_problem_ids=args.problems)
    for problem in problems:
        adapter.validate_solver_trace_contract(problem, args.root)
    write_run_config(run_dir, method="weak_form", root=args.root, model=args.model, problems=problems, extra={"forward_eval": args.forward_eval})
    api_key = load_key()
    results: list[dict[str, Any]] = []
    rank_cache: dict[str, dict[str, Any]] = {}
    for start in range(0, len(problems), args.batch_size):
        batch_problems = problems[start : start + args.batch_size]
        batch_rank = []
        for problem in batch_problems:
            print(f"[rank] {problem}", flush=True)
            info = rank_terms(problem, args.root, args.top_k)
            rank_cache[problem] = info
            batch_rank.append(info)
        selections = select_with_model(args.model, batch_rank, api_key, output_dir, args.timeout)
        alias = model_alias(args.model)
        for problem in batch_problems:
            sel = selections[problem]
            selected_terms = [TERM_BY_ID[x] for x in sel["selected_term_ids"] if x in TERM_BY_ID]
            print(f"[eval] {problem} source={sel['selection_source']} terms={sel['selected_term_ids']}", flush=True)
            result = evaluate_fit(problem, args.model, selected_terms, sel["selection_source"], sel.get("reasoning", ""), rank_cache[problem], sel.get("elapsed_llm_sec"), args.root, args.forward_eval)
            result_path = output_dir / "results" / alias / f"{problem}.json"
            write_json(result_path, result)
            results.append(result)
            write_summaries(output_dir, results, args)
    summary = write_summaries(output_dir, results, args)
    print(json.dumps(summary, indent=2))
    return {"run_dir": str(run_dir), "summary": summary}


if __name__ == "__main__":
    main()
