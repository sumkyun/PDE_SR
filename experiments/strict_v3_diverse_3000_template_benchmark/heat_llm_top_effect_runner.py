#!/usr/bin/env python3
"""Run iterative LLM SR on strict_v3_diverse top-effect heat cases.

This is a thin strict_v3 wrapper around the existing strict_v2 iterative-SR
pilot runtime.  The data layout is compatible (``json/``, ``2D/``, ``sr/``),
but the strict_v2 runner intentionally rejects non-v2 metadata.  This wrapper
keeps the solver/optimizer path unchanged while relaxing the corpus contract to
``strict_v3_diverse`` and loading the OpenRouter key from ``.env`` key ``KEY``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.strict_v2_llm_method_validation import iterative_sr_pilot as pilot  # noqa: E402
from experiments.strict_v2_llm_method_validation import strict_v2_adapter as adapter  # noqa: E402
from experiments.strict_v2_llm_method_validation.pilot_utils import (  # noqa: E402
    count_status,
    load_key,
    safe_model_alias,
    write_json,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / "strict_v3_diverse_3000_template_benchmark"
DEFAULT_ROOT = PROJECT_ROOT / "data" / "benchmarks" / "strict_v3_diverse_300x2"
DEFAULT_CASE_ROWS = (
    EXPERIMENT_ROOT
    / "004_heat_counterfactual_visual_compare"
    / "heat_counterfactual_visual_compare_rows.json"
)
DEFAULT_OUTPUT_DIR = EXPERIMENT_ROOT / "006_heat_llm_top_effect_50"
STRICT_VERSION = "strict_v3_diverse"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _effect_score(row: dict[str, Any]) -> float:
    return float(row.get("selection_score") or 0.0)


def selected_cases(path: Path, top_count: int) -> list[str]:
    rows = _load_json(path)
    rows = sorted(rows, key=lambda row: (int(row.get("selection_rank") or 10**9), -_effect_score(row)))
    return [str(row["name"]) for row in rows[:top_count]]


def validate_strict_v3_solver_trace_contract(problem: str, root: str | Path | None = None) -> dict[str, Any]:
    paths = adapter.paths_for_problem(problem, root)
    meta = adapter.load_problem_meta(problem, root)
    gen = meta.get("generation") or {}
    errors: list[str] = []
    if gen.get("strict_version") != STRICT_VERSION:
        errors.append(f"strict_version={gen.get('strict_version')!r}")
    if gen.get("derivative_source") != "solver_trace":
        errors.append(f"derivative_source={gen.get('derivative_source')!r}")
    for path in paths.all_required():
        if not path.exists():
            errors.append(f"missing {path}")
    if errors:
        raise ValueError(f"{problem} violates strict_v3 solver-trace contract: {errors}")
    return {
        "problem": problem,
        "family": paths.family,
        "strict_version": gen.get("strict_version"),
        "derivative_source": gen.get("derivative_source"),
        "sr_csv_source": gen.get("sr_csv_source"),
        "candidate_id": gen.get("candidate_id"),
        "candidate_family": gen.get("candidate_family"),
        "f_scale": gen.get("f_scale"),
        "effect_metrics": gen.get("effect_metrics") or {},
        "diversity": gen.get("diversity") or {},
    }


def create_strict_v3_describe(problem: str, root: str | Path | None = None) -> str:
    meta = adapter.load_problem_meta(problem, root)
    params = adapter.pde_params_from_meta(meta)
    gen = meta.get("generation") or {}
    diversity = gen.get("diversity") or {}
    lhs = "u_tt" if params["equation_kind"] == "wave" else "u_t"
    name = "wave equation" if lhs == "u_tt" else "heat equation"
    effects = gen.get("effect_metrics") or {}
    return "\n".join(
        [
            f"Known strict_v3_diverse 1D {name} problem {problem} (spatial x0 in [0, 1]):",
            f"    {lhs} = {params['alpha']}*u_xx + {params['beta']}*u + {params['gamma']}*f(x0)",
            "Known Robin boundary at both ends: s*u_x + lambda*u = g",
            f"    left: s={params['s_left']}, lambda={params['lambda_left']}",
            f"    right: s={params['s_right']}, lambda={params['lambda_right']}",
            "",
            f"forcing family hint: {gen.get('candidate_family')}",
            f"diversity buckets: grammar={diversity.get('grammar_bucket')}, shape={diversity.get('shape_bucket')}",
            (
                "forced-vs-zero effect metrics: "
                f"effect_id={effects.get('effect_rel_id')}, "
                f"effect_ood={effects.get('effect_rel_ood')}, "
                f"late_ood={effects.get('effect_rel_late_ood')}, "
                f"final_ood={effects.get('effect_final_rel_ood')}"
            ),
            "",
            "Find the forcing f(x0). Propose coefficient-free basis terms for f only; g is fit automatically.",
            "Do not include params[], C, assignments, fitted numeric multipliers, or unsafe calls.",
        ]
    ).strip()


def strict_v3_sampler_prompt(describe: str, previous_attempt_str: str = "", variant: str = "shape_v2") -> str:
    if variant not in {"base", "shape_v2"}:
        raise ValueError(f"unknown strict_v3 prompt variant: {variant}")
    diversity_hint = ""
    if variant == "shape_v2":
        diversity_hint = """
# Shape-diverse search strategy
- Do NOT default to only low-frequency Fourier terms.
- Try at least one localized candidate and one mixed/global candidate.
- Useful basis families include:
  - np.sin(k*np.pi*x0), np.cos(k*np.pi*x0)
  - powers such as x0, x0**2, (x0-c)**2
  - localized Gaussian products such as np.exp(-((x0-c)/w)**2)*np.sin(k*np.pi*x0)
  - smooth steps such as np.tanh(a*(x0-c))
  - rational bumps such as 1/(1 + a*(x0-c)**2)
- If previous attempts overuse simple sin/cos, switch to localized Gaussian,
  polynomial, tanh step, rational bump, or products of those shapes.
""".strip()
    return f"""You are discovering the UNKNOWN forcing term f(x0) of a KNOWN strict_v3_diverse PDE.

# System
{describe}

{previous_attempt_str}
# Rules (STRICT)
- Propose terms for f ONLY. The Robin boundary constant g is fit automatically.
- Return coefficient-free basis terms only. Do NOT include params[], C, fitted numeric multipliers, or assignments.
- Allowed shapes: 1, powers of x0 or (x0-c), np.sin/np.cos Fourier terms, np.tanh smooth steps, np.exp Gaussian bumps, localized products of allowed shapes, and rational smooth terms.
- Use variable x0 only. Use np.pi for pi. Do not use x1, u, random, imports, or unsafe calls.
- Propose 1 to 5 terms per candidate and exactly 3 candidates.
- Differ from previous attempts when shown.
{diversity_hint}

Return ONLY compact valid JSON with this schema:
{{"ode_pairs":[{{"f":[{{"term":"np.sin(np.pi*x0)","reasoning":"basis"}}],"pair_reasoning":"short"}}]}}
""".strip()


def install_strict_v3_patches() -> dict[str, Any]:
    originals = {
        "validate_solver_trace_contract": adapter.validate_solver_trace_contract,
        "create_describe": adapter.create_describe,
        "strict_v2_sampler_prompt": pilot.strict_v2_sampler_prompt,
    }
    adapter.validate_solver_trace_contract = validate_strict_v3_solver_trace_contract
    adapter.create_describe = create_strict_v3_describe
    pilot.strict_v2_sampler_prompt = strict_v3_sampler_prompt
    return originals


def restore_patches(originals: dict[str, Any]) -> None:
    adapter.validate_solver_trace_contract = originals["validate_solver_trace_contract"]
    adapter.create_describe = originals["create_describe"]
    pilot.strict_v2_sampler_prompt = originals["strict_v2_sampler_prompt"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="strict_v3 top-effect heat iterative LLM SR runner")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--cases-from", type=Path, default=DEFAULT_CASE_ROWS)
    ap.add_argument("--top-count", type=int, default=10)
    ap.add_argument("--problems", nargs="*", default=None)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--model", default=adapter.DEFAULT_MODEL)
    ap.add_argument("--evolution-num", type=int, default=50)
    ap.add_argument("--num-equations", type=int, default=3)
    ap.add_argument("--max-params", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--max-retries", type=int, default=1)
    ap.add_argument("--prompt-variant", choices=["base", "shape_v2"], default="shape_v2")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.model != adapter.DEFAULT_MODEL:
        raise ValueError(f"strict_v3 runner currently allows exactly {adapter.DEFAULT_MODEL!r}, got {args.model!r}")
    root = args.root.resolve()
    cases = args.problems or selected_cases(args.cases_from, args.top_count)
    key = load_key()
    if key:
        os.environ["OPENROUTER_API_KEY"] = key

    run_id = args.run_id or f"strict_v3_top_effect_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    run_dir = args.output_dir.resolve() / run_id
    iterative_dir = run_dir / "iterative_sr"
    iterative_dir.mkdir(parents=True, exist_ok=args.resume)

    originals = install_strict_v3_patches()
    rows: list[dict[str, Any]] = []
    row_path = iterative_dir / "rows.json"
    if args.resume and row_path.exists():
        try:
            existing = _load_json(row_path)
            if isinstance(existing, list):
                rows = existing
        except Exception:
            rows = []
    completed = {str(row.get("problem")) for row in rows if row.get("status") == "llm_success"}
    try:
        for idx, problem in enumerate(cases, start=1):
            if args.resume and problem in completed:
                print(f"[strict_v3] {problem} already complete; skipping", flush=True)
                continue
            print(
                f"[strict_v3] {idx}/{len(cases)} problem={problem} evolution_num={args.evolution_num}",
                flush=True,
            )
            row = pilot.run_problem(
                problem=problem,
                model=args.model,
                root=root,
                out_dir=iterative_dir,
                api_key=key,
                evolution_num=args.evolution_num,
                timeout=args.timeout,
                max_retries=args.max_retries,
                num_equations=args.num_equations,
                max_params=args.max_params,
                prompt_variant=args.prompt_variant,
            )
            write_json(iterative_dir / "results" / f"{problem}.json", row)
            rows = [r for r in rows if r.get("problem") != problem]
            rows.append(row)
            write_json(row_path, rows)
            write_json(iterative_dir / "summary.json", build_summary(args, run_dir, iterative_dir, root, cases, rows))
    finally:
        restore_patches(originals)

    summary = build_summary(args, run_dir, iterative_dir, root, cases, rows)
    write_json(run_dir / "run_config.json", run_config(args, root, cases))
    write_json(iterative_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return {"run_dir": str(run_dir), "summary": summary}


def run_config(args: argparse.Namespace, root: Path, cases: list[str]) -> dict[str, Any]:
    return {
        "method": "strict_v3_top_effect_iterative_sr",
        "root": str(root),
        "cases_from": str(args.cases_from),
        "cases": cases,
        "model": args.model,
        "evolution_num": args.evolution_num,
        "num_equations": args.num_equations,
        "max_params": args.max_params,
        "timeout": args.timeout,
        "max_retries": args.max_retries,
        "prompt_variant": args.prompt_variant,
    }


def build_summary(
    args: argparse.Namespace,
    run_dir: Path,
    iterative_dir: Path,
    root: Path,
    cases: list[str],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        **run_config(args, root, cases),
        "run_dir": str(run_dir),
        "iterative_dir": str(iterative_dir),
        "safe_model_alias": safe_model_alias(args.model),
        "result_count": len(rows),
        "status_counts": count_status(rows),
        "rows_path": str(iterative_dir / "rows.json"),
    }


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
