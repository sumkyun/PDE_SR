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
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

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
PROMPT_VARIANTS = ("observable_v1", "base", "shape_v2")
PROMPT_VARIANT_NOTES = {
    "observable_v1": "observable-data-conditioned prompt with no hidden metadata leakage",
    "base": "same required-condition prompt without extra observable search guidance",
    "shape_v2": "deprecated compatibility alias for observable_v1; old shape-diverse wording is intentionally retired",
}
HYPOTHESIS_VARIANTS = (
    "three_way_plus_residual",
    "three_way_comparison",
    "residual_location_summary",
    "none",
    "no_hypothesis_baseline",
)
LEAKAGE_MARKERS = (
    "candidate_family",
    "candidate family",
    "forcing family hint",
    "diversity bucket",
    "diversity buckets",
    "grammar_bucket",
    "grammar bucket",
    "shape_bucket",
    "shape bucket",
    "candidate_metadata",
    "candidate metadata",
)
PROMPT_POLLUTION_MARKERS = ("gaussian", "rational bump", "fourier")
GUIDANCE_REPLACEMENTS = (
    (
        re.compile(r"\bGaussian derivatives?\b", re.IGNORECASE),
        "new unsupported localized derivative terms",
    ),
    (
        re.compile(r"\bGaussians?\b", re.IGNORECASE),
        "the observed np.exp localized term",
    ),
    (re.compile(r"\bFourier\b", re.IGNORECASE), "oscillatory"),
    (re.compile(r"\brational bumps?\b", re.IGNORECASE), "reciprocal-local terms"),
)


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
    """Build the LLM-visible strict_v3 system description.

    This intentionally omits the benchmark problem id and generator metadata.
    strict_v3 case ids encode hidden construction labels such as ``GSTEPSMIX``;
    exposing them would leak the very symbolic family information the sampler is
    supposed to infer from observable evidence.
    """
    meta = adapter.load_problem_meta(problem, root)
    params = adapter.pde_params_from_meta(meta)
    gen = meta.get("generation") or {}
    lhs = "u_tt" if params["equation_kind"] == "wave" else "u_t"
    name = "wave equation" if lhs == "u_tt" else "heat equation"
    effects = gen.get("effect_metrics") or {}
    return "\n".join(
        [
            f"Known 1D {name} case (spatial variable x0 in [0, 1]):",
            f"    {lhs} = {params['alpha']}*u_xx + {params['beta']}*u + {params['gamma']}*f(x0)",
            "Known Robin boundary at both ends: s*u_x + lambda*u = g",
            f"    left: s={params['s_left']}, lambda={params['lambda_left']}",
            f"    right: s={params['s_right']}, lambda={params['lambda_right']}",
            "",
            (
                "Observable forced-vs-zero scalar effect metrics: "
                f"id_window={effects.get('effect_rel_id')}, "
                f"ood_window={effects.get('effect_rel_ood')}, "
                f"late_ood_window={effects.get('effect_rel_late_ood')}, "
                f"final_ood_state={effects.get('effect_final_rel_ood')}"
            ),
            "",
            "Find the forcing f(x0). Propose coefficient-free basis terms for f only; g is fit automatically.",
            "Do not include params[], C, assignments, fitted numeric multipliers, or unsafe calls.",
        ]
    ).strip()


def strict_v3_sampler_prompt(describe: str, previous_attempt_str: str = "", variant: str = "observable_v1") -> str:
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"unknown strict_v3 prompt variant: {variant}")
    observable_strategy = ""
    if variant in {"observable_v1", "shape_v2"}:
        observable_strategy = """
# Observable-data-conditioned search guidance
- Use only the system description, previous optimized attempts, scalar scores, and any hypothesis feedback shown below.
- Do not infer anything from benchmark names, generator labels, hidden metadata, or unavailable answer formulas.
- Prefer structural changes that are motivated by the displayed evidence: location-dependent transitions, boundary-local behavior, smooth nonlinear variation, oscillatory variation, or low-order trends may be tried when the evidence supports them.
- If feedback says a structure was weak or redundant, modify the mathematical structure rather than only changing a number.
""".strip()
    return f"""You are a helpful assistant tasked with discovering mathematical term structures for a scientific PDE system.
Complete the candidate term lists below using the physical meaning and observable evidence only.

# System Description
{describe}

{previous_attempt_str}
[Required Conditions (Violation Will Cause Errors)]
1. You can use: import numpy as np
2. Target System Context: input variable is x0 only.
   - This is a 1D spatial forcing discovery task.
   - Variables x1 and above do not exist for f.
3. Term Format: Propose terms WITHOUT outer coefficients. The system automatically attaches trainable parameters.
   - Correct: "x0", "np.sin(np.pi*x0)", "np.tanh(20*(x0-0.5))"
   - Incorrect: "params[0]*x0", "C*x0", "0.5*x0"
4. Internal numerical constants are allowed only when they are part of the term structure.
   - Example: "np.sin(2*np.pi*x0)" or "np.tanh(20*(x0-0.5))"
   - The system will still attach an outer trainable coefficient to each term.
5. Symbolic constants are forbidden. Use numeric values or np.pi, not names like k, c, a, g, or lambda.
6. No leakage: do not rely on hidden answer symbols, generator metadata, benchmark ids, or raw data tables. Only the displayed observable evidence is available.
7. No duplicates: do not repeat an identical candidate from previous attempts; structural modification is required.
8. Reasoning required: provide a short physical/mathematical reason for every proposed term.
9. Propose 1 to 5 terms per candidate and exactly 3 candidates.
{observable_strategy}

[Example]
f: ["np.sin(np.pi*x0)", "np.tanh(20*(x0-0.5))"]

Return ONLY compact valid JSON with this schema:
{{"ode_pairs":[{{"f":[{{"term":"np.sin(np.pi*x0)","reasoning":"one-line reason"}}],"pair_reasoning":"short candidate-level reason"}}]}}
""".strip()


def prompt_has_leakage(text: str, problem: str | None = None, true_expr: str | None = None) -> list[str]:
    """Return leakage markers found in an LLM-visible prompt."""
    lowered = str(text or "").lower()
    normalized = re.sub(r"[\s_]+", " ", lowered)
    found = []
    for marker in LEAKAGE_MARKERS:
        marker_lower = marker.lower()
        marker_normalized = re.sub(r"[\s_]+", " ", marker_lower)
        if marker_lower in lowered or marker_normalized in normalized:
            found.append(marker)
    if problem and str(problem).lower() in lowered:
        found.append("problem_id")
    if true_expr and str(true_expr).strip() and str(true_expr).strip().lower() in lowered:
        found.append("true_forcing_expression")
    return found


def _raw_model_content(raw_msg: Any) -> str:
    content = getattr(raw_msg, "content", "")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        content = "\n".join(parts)
    return str(content or "")


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("inf")


def _format_scores(scores: dict[str, Any] | None) -> str:
    if not scores:
        return "none"
    return ", ".join(f"{key}: {_to_float(val):.6e}" for key, val in sorted(scores.items()))


def _format_system_for_hypothesis(system: dict[str, Any] | None, col_to_label: dict[str, str] | None = None) -> str:
    if not system:
        return "None"
    from utils import code_to_equation

    lines: list[str] = []
    codes = system.get("codes") or {}
    params = system.get("dim_params") or {}
    scores = system.get("dim_scores") or {}
    for dim_name in sorted(codes):
        label = (col_to_label or {}).get(dim_name, dim_name)
        code = codes.get(dim_name)
        p_list = params.get(dim_name, [])
        if hasattr(p_list, "tolist"):
            p_list = p_list.tolist()
        if code and len(p_list) > 0:
            lines.append(f"{code_to_equation(code, label, p_list)}   (MSE: {_to_float(scores.get(dim_name)):.6e})")
        else:
            lines.append(f"{label}: No valid equation")
    return "\n".join(lines) if lines else "None"


def _compact_term_list(system: dict[str, Any] | None, forcing_col: str) -> str:
    if not system:
        return "None"
    code = ((system.get("codes") or {}).get(forcing_col) or "").strip()
    if not code:
        return "None"
    # Keep prompt compact and avoid raw full code blocks.
    return " ".join(line.strip() for line in code.splitlines() if line.strip().startswith("return "))[:500] or "None"


def _residual_location_summary(chain: Any, system: dict[str, Any] | None, bins: int = 4) -> str:
    if not system:
        return "No residual-location summary available."
    from utils import get_x_arrays_for_function, make_function_from_code

    func_names = chain.get_func_names()
    forcing_col = chain.llm_field_to_col.get("f", func_names[0])
    target_cols = chain.get_target_cols()
    target_col = target_cols[0] if target_cols else forcing_col
    code = (system.get("codes") or {}).get(forcing_col)
    params = (system.get("dim_params") or {}).get(forcing_col, [])
    if hasattr(params, "tolist"):
        params = params.tolist()
    if not code or target_col not in chain.df_train.columns:
        return "No residual-location summary available."
    try:
        func = make_function_from_code(code, forcing_col)
        params_arr = np.asarray(params, dtype=float)
        args = get_x_arrays_for_function(func, chain.df_train, params_arr)
        pred = np.asarray(func(*args), dtype=float)
        y_true = chain.df_train[target_col].to_numpy(dtype=float)
        xs = chain.df_train["x0"].to_numpy(dtype=float)
        abs_res = np.abs(pred - y_true)
    except Exception as exc:
        return f"Residual-location summary unavailable: {exc!r}"

    if xs.size == 0:
        return "No residual-location summary available."
    edges = np.linspace(float(np.nanmin(xs)), float(np.nanmax(xs)), bins + 1)
    rows = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if i == bins - 1:
            mask = (xs >= lo) & (xs <= hi)
        else:
            mask = (xs >= lo) & (xs < hi)
        if not np.any(mask):
            continue
        rows.append(
            {
                "interval": f"x0 in [{lo:.2f}, {hi:.2f}]",
                "mean_abs_residual": float(np.mean(abs_res[mask])),
                "max_abs_residual": float(np.max(abs_res[mask])),
            }
        )
    rows.sort(key=lambda row: row["mean_abs_residual"], reverse=True)
    if not rows:
        return "No residual-location summary available."
    lines = ["Compact residual-location summary for the current best candidate:"]
    for row in rows[: min(3, len(rows))]:
        lines.append(
            f"- {row['interval']}: mean_abs={row['mean_abs_residual']:.6e}, max_abs={row['max_abs_residual']:.6e}"
        )
    return "\n".join(lines)


def build_hypothesis_prompt(chain: Any, state: dict[str, Any], selected_state: dict[str, Any], variant: str) -> str:
    if variant not in HYPOTHESIS_VARIANTS:
        raise ValueError(f"unknown hypothesis variant: {variant}")
    if variant in {"none", "no_hypothesis_baseline"}:
        return ""

    func_names = chain.get_func_names()
    forcing_col = chain.llm_field_to_col.get("f", func_names[0])
    previous = state.get("previous_generation_ode_system")
    current = selected_state.get("current_ode_system")
    global_best = selected_state.get("best_ode_system")

    evidence_sections: list[str] = []
    if variant in {"three_way_comparison", "three_way_plus_residual"}:
        evidence_sections.append(
            "\n".join(
                [
                    "=== Three-way comparison of observable attempts ===",
                    "[Global best so far]",
                    _format_system_for_hypothesis(global_best, chain.col_to_label),
                    "",
                    "[Previous iteration best]",
                    _format_system_for_hypothesis(previous, chain.col_to_label),
                    "",
                    "[Current iteration best]",
                    _format_system_for_hypothesis(current, chain.col_to_label),
                    "",
                    f"Current scalar scores: {_format_scores((current or {}).get('dim_scores'))}",
                    f"Global scalar scores: {_format_scores((global_best or {}).get('dim_scores'))}",
                    f"Current compact f structure: {_compact_term_list(current, forcing_col)}",
                ]
            )
        )
    if variant in {"residual_location_summary", "three_way_plus_residual"}:
        evidence_sections.append(_residual_location_summary(chain, current))

    evidence = "\n\n".join(evidence_sections).strip() or "No evidence available."
    return f"""You are a hypothesis generator for PDE symbolic term discovery.
Your job is not to propose final coefficients or reveal a hidden answer. You only diagnose the evaluated sampler outputs and write concise guidance for the next sampler prompt.

# System Description
{state.get("describe", "")}

# Observable Evidence
{evidence}

[Required Conditions]
1. Do not claim access to the true forcing formula or any non-observable benchmark construction metadata.
2. Use only the observable system description, scalar scores, candidate terms, and residual-location summary shown above.
3. Explain why the current structures likely failed or succeeded.
4. Identify promising, weak, redundant, or misleading structures.
5. Give concrete structural guidance for the next sampler. The sampler will still produce coefficient-free terms.
6. Keep the guidance short enough to paste into the next sampler prompt.
7. When discussing weak terms, cite the exact observed expression or a neutral structural description. Do not introduce broad family labels or new term categories that are not supported by the evidence.

Return ONLY valid JSON:
{{
  "diagnosis": "short diagnosis",
  "promising_structures": ["..."],
  "weak_or_misleading_structures": ["..."],
  "next_sampler_guidance": ["..."],
  "avoid_repeating": ["..."]
}}
""".strip()


def guidance_from_hypothesis(parsed: dict[str, Any]) -> str:
    def clean_text(value: Any) -> str:
        text = str(value or "").strip()
        for pattern, replacement in GUIDANCE_REPLACEMENTS:
            text = pattern.sub(replacement, text)
        return text

    diagnosis = clean_text(parsed.get("diagnosis"))
    promising = [clean_text(x) for x in parsed.get("promising_structures") or [] if clean_text(x)]
    weak = [clean_text(x) for x in parsed.get("weak_or_misleading_structures") or [] if clean_text(x)]
    next_guidance = [clean_text(x) for x in parsed.get("next_sampler_guidance") or [] if clean_text(x)]
    avoid = [clean_text(x) for x in parsed.get("avoid_repeating") or [] if clean_text(x)]
    lines = ["### HYPOTHESIS FEEDBACK FOR NEXT SAMPLER"]
    if diagnosis:
        lines.append(f"Diagnosis: {diagnosis}")
    if promising:
        lines.append("Promising structures to consider:")
        lines.extend(f"- {x}" for x in promising[:4])
    if weak:
        lines.append("Weak or misleading structures:")
        lines.extend(f"- {x}" for x in weak[:4])
    if next_guidance:
        lines.append("Next structural changes to try:")
        lines.extend(f"- {x}" for x in next_guidance[:5])
    if avoid:
        lines.append("Avoid repeating exactly:")
        lines.extend(f"- {x}" for x in avoid[:4])
    return "\n".join(lines).strip()


def deterministic_hypothesis_for_smoke() -> dict[str, Any]:
    return {
        "diagnosis": "The current candidate is treated as an observable approximation; improve by changing structure rather than only retuning constants.",
        "promising_structures": ["smooth transition terms when residuals concentrate on one side of x0"],
        "weak_or_misleading_structures": ["repeating the same low-order or oscillatory-only structure without evidence"],
        "next_sampler_guidance": [
            "Use the residual-location summary to place transitions or local variation.",
            "Keep candidate terms coefficient-free and use only x0 with numeric constants.",
        ],
        "avoid_repeating": ["exact duplicate term lists from the previous attempt"],
    }


class _SmokeChain:
    """Tiny chain facade used only for deterministic prompt-loop smoke output."""

    def __init__(self, df_train: Any):
        self.df_train = df_train
        self.llm_field_to_col = {"f": "x0_t"}
        self.col_to_label = {"x0_t": "f", "x1_t": "g"}

    def get_func_names(self) -> list[str]:
        return ["x0_t", "x1_t"]

    def get_target_cols(self) -> list[str]:
        return ["x0_t", "x1_t"]


def run_prompt_loop_smoke(args: argparse.Namespace, root: Path, cases: list[str], run_dir: Path) -> dict[str, Any]:
    """Write deterministic prompt-loop evidence without calling the sampler LLM."""
    from utils import terms_to_function_code

    problem = cases[0]
    smoke_dir = run_dir / "prompt_loop_smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    meta = adapter.load_problem_meta(problem, root)
    true_expr = ((meta.get("f") or meta.get("forcing_term") or {}).get("python") or "")
    describe = create_strict_v3_describe(problem, root)
    prompt_iter1 = strict_v3_sampler_prompt(describe, "", variant=args.prompt_variant)

    f_code, _ = terms_to_function_code(["x0"], "x0_t", 2, args.max_params)
    g_code, _ = terms_to_function_code(["1"], "x1_t", 2, args.max_params)
    fake_system = {
        "codes": {"x0_t": f_code, "x1_t": g_code},
        "dim_params": {"x0_t": np.asarray([1.0]), "x1_t": np.asarray([0.0])},
        "dim_scores": {"x0_t": 1.0e-2, "x1_t": 1.0e-2},
        "dim_opt_methods": {"x0_t": "dry_run", "x1_t": "dry_run"},
        "term_reasonings": {"x0_t": ["dry-run linear term"], "x1_t": ["boundary constant"]},
    }
    df_train, _, _ = adapter.load_dataframes(problem, dim=2, root=root)
    chain = _SmokeChain(df_train)
    state = {
        "describe": describe,
        "previous_generation_ode_system": None,
        "current_iteration": 1,
    }
    selected_state = {
        "current_ode_system": fake_system,
        "best_ode_system": fake_system,
    }
    hypothesis_prompt = build_hypothesis_prompt(chain, state, selected_state, args.hypothesis_feedback)
    parsed = deterministic_hypothesis_for_smoke() if hypothesis_prompt else None
    guidance = guidance_from_hypothesis(parsed) if parsed else ""
    prompt_iter2 = strict_v3_sampler_prompt(describe, guidance, variant=args.prompt_variant)
    leakage = {
        "iter1": prompt_has_leakage(prompt_iter1, problem=problem, true_expr=true_expr),
        "hypothesis": prompt_has_leakage(hypothesis_prompt, problem=problem, true_expr=true_expr),
        "iter2": prompt_has_leakage(prompt_iter2, problem=problem, true_expr=true_expr),
    }
    record = {
        "problem_for_internal_audit_only": problem,
        "prompt_variant": args.prompt_variant,
        "hypothesis_feedback": args.hypothesis_feedback,
        "describe": describe,
        "sampler_prompt_iter1": prompt_iter1,
        "hypothesis_prompt": hypothesis_prompt,
        "hypothesis_parsed": parsed,
        "hypothesis_guidance": guidance,
        "sampler_prompt_iter2": prompt_iter2,
        "hypothesis_guidance_in_prompt_iter2": bool(guidance and guidance in prompt_iter2),
        "leakage_markers": leakage,
    }
    smoke_path = smoke_dir / f"{problem}_prompt_loop_smoke.json"
    smoke_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "method": "strict_v3_prompt_loop_smoke",
        "run_dir": str(run_dir),
        "smoke_path": str(smoke_path),
        "case_count": 1,
        "hypothesis_guidance_in_prompt_iter2": record["hypothesis_guidance_in_prompt_iter2"],
        "leakage_marker_count": sum(len(v) for v in leakage.values()),
    }
    write_json(run_dir / "run_config.json", run_config(args, root, cases))
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return {"run_dir": str(run_dir), "summary": summary}


def summarize_hypothesis_feedback(raw_dir: Path, problem: str) -> dict[str, Any]:
    """Summarize hypothesis-feedback sidecars for a live iterative run."""
    hyp_dir = raw_dir / "hypothesis_feedback"
    records: list[dict[str, Any]] = []
    for path in sorted(hyp_dir.glob(f"{problem}_iter*.json")):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            item["path"] = str(path)
            records.append(item)
        except Exception as exc:
            records.append({"path": str(path), "parse_ok": False, "error": repr(exc)})

    sampler_records: list[dict[str, Any]] = []
    sampler_parse_errors: list[dict[str, str]] = []
    for path in sorted(raw_dir.glob(f"{problem}_iter*.json")):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            item["path"] = str(path)
            sampler_records.append(item)
        except Exception as exc:
            sampler_parse_errors.append({"path": str(path), "error": repr(exc)})

    parse_ok_count = sum(1 for item in records if item.get("parse_ok"))
    error_count = sum(1 for item in records if item.get("error") or not item.get("parse_ok"))
    guidance_count = sum(1 for item in records if str(item.get("guidance") or "").strip())
    injection_count = sum(1 for item in sampler_records if item.get("hypothesis_guidance_in_prompt"))
    return {
        "record_count": len(records),
        "parse_ok_count": parse_ok_count,
        "error_count": error_count,
        "guidance_count": guidance_count,
        "sampler_prompt_record_count": len(sampler_records),
        "sampler_prompt_parse_error_count": len(sampler_parse_errors),
        "guidance_injection_count": injection_count,
        "sampler_prompt_parse_errors": sampler_parse_errors,
        "records": [
            {
                "path": item.get("path"),
                "iteration": item.get("iteration"),
                "parse_ok": bool(item.get("parse_ok")),
                "error": item.get("error"),
                "guidance_present": bool(str(item.get("guidance") or "").strip()),
            }
            for item in records
        ],
    }


def attach_hypothesis_accounting(row: dict[str, Any], raw_dir: Path, problem: str, hypothesis_variant: str) -> dict[str, Any]:
    """Expose hypothesis-loop health in the result row instead of hiding sidecar failures."""
    enabled = hypothesis_variant not in {"none", "no_hypothesis_baseline"}
    sampler_success = bool(row.get("llm_success"))
    summary = summarize_hypothesis_feedback(raw_dir, problem) if enabled else {
        "record_count": 0,
        "parse_ok_count": 0,
        "error_count": 0,
            "guidance_count": 0,
            "sampler_prompt_record_count": 0,
            "sampler_prompt_parse_error_count": 0,
            "guidance_injection_count": 0,
            "sampler_prompt_parse_errors": [],
            "records": [],
        }
    missing_guidance_injection = (
        enabled
        and summary["guidance_count"] > 0
        and summary["sampler_prompt_record_count"] > 1
        and summary["guidance_injection_count"] == 0
    )
    hypothesis_success = (not enabled) or (
        summary["record_count"] > 0
        and summary["error_count"] == 0
        and summary.get("sampler_prompt_parse_error_count", 0) == 0
        and not missing_guidance_injection
    )
    row["hypothesis_feedback"] = {
        "variant": hypothesis_variant,
        "enabled": enabled,
        "success": hypothesis_success,
        **summary,
    }
    row["sampler_success"] = sampler_success
    row["hypothesis_success"] = hypothesis_success
    row["combined_success"] = bool(sampler_success and hypothesis_success)
    if enabled:
        if summary["record_count"] == 0:
            row["status"] = "hypothesis_error"
            row["llm_success"] = False
            row["error"] = "hypothesis feedback enabled but no hypothesis records were produced"
        elif summary["error_count"] > 0:
            row["status"] = "hypothesis_error"
            row["llm_success"] = False
            row["error"] = f"hypothesis feedback failed in {summary['error_count']} record(s)"
        elif summary.get("sampler_prompt_parse_error_count", 0) > 0:
            row["status"] = "hypothesis_error"
            row["llm_success"] = False
            row["error"] = (
                "hypothesis feed accounting could not parse "
                f"{summary['sampler_prompt_parse_error_count']} sampler prompt record(s)"
            )
        elif missing_guidance_injection:
            row["status"] = "hypothesis_error"
            row["llm_success"] = False
            row["error"] = "hypothesis guidance was produced but not found in any later sampler prompt"
    return row


def summarize_prompt_leakage(raw_dir: Path, problem: str, true_expr: str | None = None) -> dict[str, Any]:
    """Persist live prompt leakage/pollution checks next to run accounting."""
    prompts: list[dict[str, Any]] = []
    parse_errors: list[dict[str, str]] = []
    for path in sorted(raw_dir.glob(f"{problem}_iter*.json")):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            parse_errors.append({"path": str(path), "kind": "sampler", "error": repr(exc)})
            continue
        prompt = str(item.get("sampler_prompt") or "")
        if prompt:
            prompts.append({"path": str(path), "kind": "sampler", "prompt": prompt})
    for path in sorted((raw_dir / "hypothesis_feedback").glob(f"{problem}_iter*.json")):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            parse_errors.append({"path": str(path), "kind": "hypothesis", "error": repr(exc)})
            continue
        prompt = str(item.get("prompt") or "")
        if prompt:
            prompts.append({"path": str(path), "kind": "hypothesis", "prompt": prompt})

    prompt_results = []
    marker_count = 0
    pollution_count = 0
    for item in prompts:
        leakage = prompt_has_leakage(item["prompt"], problem=problem, true_expr=true_expr)
        lowered = item["prompt"].lower()
        pollution = [marker for marker in PROMPT_POLLUTION_MARKERS if marker in lowered]
        marker_count += len(leakage)
        pollution_count += len(pollution)
        prompt_results.append(
            {
                "path": item["path"],
                "kind": item["kind"],
                "leakage_markers": leakage,
                "pollution_markers": pollution,
            }
        )
    return {
        "checked_prompt_count": len(prompts),
        "parse_error_count": len(parse_errors),
        "leakage_marker_count": marker_count,
        "pollution_marker_count": pollution_count,
        "parse_errors": parse_errors,
        "prompt_results": prompt_results,
    }


def attach_prompt_leakage_accounting(row: dict[str, Any], raw_dir: Path, problem: str, root: Path) -> dict[str, Any]:
    meta = adapter.load_problem_meta(problem, root)
    true_expr = ((meta.get("f") or meta.get("forcing_term") or {}).get("python") or "")
    summary = summarize_prompt_leakage(raw_dir, problem, true_expr=true_expr)
    row["prompt_leakage"] = {
        **summary,
        "success": (
            summary["parse_error_count"] == 0
            and summary["leakage_marker_count"] == 0
            and summary["pollution_marker_count"] == 0
        ),
    }
    return row


def aggregate_hypothesis_feedback(rows: list[dict[str, Any]], hypothesis_variant: str) -> dict[str, Any]:
    enabled = hypothesis_variant not in {"none", "no_hypothesis_baseline"}
    summaries = [row.get("hypothesis_feedback") or {} for row in rows]
    return {
        "variant": hypothesis_variant,
        "enabled": enabled,
        "problem_count": len(rows),
        "record_count": sum(int(s.get("record_count") or 0) for s in summaries),
        "parse_ok_count": sum(int(s.get("parse_ok_count") or 0) for s in summaries),
        "error_count": sum(int(s.get("error_count") or 0) for s in summaries),
        "guidance_count": sum(int(s.get("guidance_count") or 0) for s in summaries),
        "sampler_prompt_parse_error_count": sum(
            int(s.get("sampler_prompt_parse_error_count") or 0) for s in summaries
        ),
        "guidance_injection_count": sum(int(s.get("guidance_injection_count") or 0) for s in summaries),
        "sampler_success_count": sum(1 for row in rows if row.get("sampler_success") is True),
        "hypothesis_success_count": sum(1 for row in rows if row.get("hypothesis_success") is True),
        "combined_success_count": sum(1 for row in rows if row.get("combined_success") is True),
    }


def aggregate_prompt_leakage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = [row.get("prompt_leakage") or {} for row in rows]
    return {
        "problem_count": len(rows),
        "checked_prompt_count": sum(int(s.get("checked_prompt_count") or 0) for s in summaries),
        "parse_error_count": sum(int(s.get("parse_error_count") or 0) for s in summaries),
        "leakage_marker_count": sum(int(s.get("leakage_marker_count") or 0) for s in summaries),
        "pollution_marker_count": sum(int(s.get("pollution_marker_count") or 0) for s in summaries),
        "success_count": sum(1 for s in summaries if s.get("success") is True),
    }


def make_hypothesis_post_select_hook(raw_dir: Path, hypothesis_variant: str, dry_run_hypothesis: bool = False):
    from experiments.strict_v2_llm_method_validation.strict_v2_terms import extract_json_object

    def post_select_with_hypothesis(self, state, selected):
        if hypothesis_variant in {"none", "no_hypothesis_baseline"}:
            feedback = {
                "variant": hypothesis_variant,
                "enabled": False,
                "guidance": "",
                "parsed": None,
            }
            return {**selected, "hypothesis_feedback": feedback, "hypothesis_guidance": ""}

        prompt = build_hypothesis_prompt(self, state, selected, hypothesis_variant)
        iteration = state.get("current_iteration") or "unknown"
        problem = getattr(self, "problem_name", "unknown_problem") or "unknown_problem"
        record_path = raw_dir / "hypothesis_feedback" / f"{problem}_iter{iteration}_{int(time.time() * 1000)}.json"
        record = {
            "problem": problem,
            "iteration": iteration,
            "variant": hypothesis_variant,
            "prompt": prompt,
            "parse_ok": False,
            "parsed": None,
            "guidance": "",
            "error": None,
        }
        try:
            if dry_run_hypothesis:
                parsed = deterministic_hypothesis_for_smoke()
                raw_content = json.dumps(parsed, ensure_ascii=False)
            else:
                raw_msg = self.llm.invoke(prompt)
                raw_content = _raw_model_content(raw_msg)
                parsed = extract_json_object(raw_content)
            if not isinstance(parsed, dict):
                raise ValueError("hypothesis response must be a JSON object")
            guidance = guidance_from_hypothesis(parsed)
            record.update({"parse_ok": True, "raw_content": raw_content, "parsed": parsed, "guidance": guidance})
            feedback = {
                "variant": hypothesis_variant,
                "enabled": True,
                "prompt_path": str(record_path),
                "guidance": guidance,
                "parsed": parsed,
            }
            return {**selected, "hypothesis_feedback": feedback, "hypothesis_guidance": guidance}
        except Exception as exc:
            record["error"] = repr(exc)
            feedback = {
                "variant": hypothesis_variant,
                "enabled": True,
                "prompt_path": str(record_path),
                "guidance": "",
                "parsed": None,
                "error": repr(exc),
            }
            return {**selected, "hypothesis_feedback": feedback, "hypothesis_guidance": ""}
        finally:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    return post_select_with_hypothesis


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
    ap.add_argument("--prompt-variant", choices=PROMPT_VARIANTS, default="observable_v1")
    ap.add_argument("--hypothesis-feedback", choices=HYPOTHESIS_VARIANTS, default="three_way_plus_residual")
    ap.add_argument("--dry-run-hypothesis", action="store_true", help="Use deterministic hypothesis JSON for prompt-loop smoke tests instead of an LLM hypothesis call")
    ap.add_argument("--dry-run-prompt-loop", action="store_true", help="Write prompt1 -> hypothesis -> prompt2 smoke artifacts without calling the sampler LLM")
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
    iterative_dir.mkdir(parents=True, exist_ok=args.resume or args.dry_run_prompt_loop)

    if args.dry_run_prompt_loop:
        return run_prompt_loop_smoke(args, root, cases, run_dir)

    post_select_hook = make_hypothesis_post_select_hook(
        raw_dir=iterative_dir / "raw_responses",
        hypothesis_variant=args.hypothesis_feedback,
        dry_run_hypothesis=args.dry_run_hypothesis,
    )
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
            prompt_builder=strict_v3_sampler_prompt,
            contract_validator=validate_strict_v3_solver_trace_contract,
            describe_loader=lambda problem_name, _root=root: create_strict_v3_describe(problem_name, _root),
            dataframes_loader=lambda problem_name, dim=2, _root=root: adapter.load_dataframes(
                problem_name,
                dim=dim,
                root=_root,
            ),
            raw_grids_loader=lambda problem_name, _root=root: adapter.load_raw_grids(problem_name, root=_root),
            pde_params_loader=lambda problem_name, _root=root: adapter.pde_params_from_meta(
                adapter.load_problem_meta(problem_name, root=_root)
            ),
            post_select_best_hook=post_select_hook,
        )
        row = attach_hypothesis_accounting(
            row,
            iterative_dir / "raw_responses",
            problem,
            args.hypothesis_feedback,
        )
        row = attach_prompt_leakage_accounting(
            row,
            iterative_dir / "raw_responses",
            problem,
            root,
        )
        write_json(iterative_dir / "results" / f"{problem}.json", row)
        rows = [r for r in rows if r.get("problem") != problem]
        rows.append(row)
        write_json(row_path, rows)
        write_json(iterative_dir / "summary.json", build_summary(args, run_dir, iterative_dir, root, cases, rows))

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
        "prompt_variant_note": PROMPT_VARIANT_NOTES.get(args.prompt_variant),
        "hypothesis_feedback": args.hypothesis_feedback,
        "dry_run_hypothesis": args.dry_run_hypothesis,
        "dry_run_prompt_loop": args.dry_run_prompt_loop,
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
        "hypothesis_feedback_summary": aggregate_hypothesis_feedback(rows, args.hypothesis_feedback),
        "prompt_leakage_summary": aggregate_prompt_leakage(rows),
    }


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
