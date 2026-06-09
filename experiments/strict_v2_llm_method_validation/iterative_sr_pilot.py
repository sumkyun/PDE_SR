#!/usr/bin/env python3
"""Iterative SR strict_v2 pilot runner with output isolation and accounting."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.strict_v2_llm_method_validation import strict_v2_adapter as adapter  # noqa: E402
from experiments.strict_v2_llm_method_validation.pilot_utils import (  # noqa: E402
    count_status,
    create_run_dir,
    enforce_only_model,
    load_key,
    safe_model_alias,
    snapshot_tree,
    diff_snapshot,
    write_json,
    write_run_config,
)
from experiments.strict_v2_llm_method_validation.strict_v2_terms import (  # noqa: E402
    extract_json_object,
    normalize_ode_pairs,
    strict_v2_sampler_prompt,
    validate_strict_v2_terms,
    validate_terms_for_evolution,
)

MICRO_PROBLEMS = ["HBENCH_STRICT_V2_002", "WBENCH_STRICT_V2_001"]
HARD_PROBLEMS = ["WBENCH_STRICT_V2_027", "WBENCH_STRICT_V2_100"]
STATUS_VALUES = {"llm_success", "credential_blocked", "parse_error", "validation_error", "fallback_or_baseline", "runtime_error"}


def accounting_row(problem: str, model: str, root: str | Path, status: str, **extra) -> dict[str, Any]:
    if status not in STATUS_VALUES:
        raise ValueError(f"bad iterative SR status: {status}")
    row = {
        "method": "iterative_sr",
        "problem": problem,
        "family": adapter.family_for_problem(problem, root),
        "model": model,
        "status": status,
        "llm_response_received": False,
        "llm_response_parsed": False,
        "terms_validated": False,
        "used_model_terms": False,
        "llm_success": False,
        "raw_response_path": None,
        "final_report_path": None,
        "error": None,
    }
    row.update(extra)
    row["llm_success"] = bool(row["llm_response_received"] and row["llm_response_parsed"] and row["terms_validated"] and row["used_model_terms"] and status == "llm_success")
    return row


def _raw_model_content(raw_msg) -> str:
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


def make_strict_sampler(raw_dir: Path):
    import evolution
    from langchain_core.messages import HumanMessage
    from with_structured_output import create_function_output_class

    @evolution.safe_node
    def strict_sampler(self, state):
        message = HumanMessage(content=[{"type": "text", "text": state["sampler_prompt"]}])
        FunctionOutput = create_function_output_class(dim=self.dim, num_equations=self.num_equations, max_params=self.max_params, field_names=self.llm_field_names)
        raw_msg = self.llm.invoke([message])
        raw_content = _raw_model_content(raw_msg)
        iteration = state.get("current_iteration") or "unknown"
        raw_path = raw_dir / f"{self.problem_name}_iter{iteration}_{int(time.time() * 1000)}.json"
        record = {"problem": self.problem_name, "iteration": iteration, "raw_content": raw_content, "parse_ok": False, "valid_pair_count": 0, "validation_errors": []}
        try:
            data = normalize_ode_pairs(extract_json_object(raw_content))
            valid_pairs = []
            for pair in data.get("ode_pairs", []):
                terms = [str(x.get("term", "")) for x in pair.get("f", []) if isinstance(x, dict)]
                ok, error, normalized = validate_strict_v2_terms(terms, max_terms=5)
                if ok:
                    valid_pairs.append({"f": [{"term": t, "reasoning": "basis"} for t in normalized], "pair_reasoning": pair.get("pair_reasoning", "")})
                else:
                    record["validation_errors"].append(error)
            data = {"ode_pairs": valid_pairs}
            parsed_obj = FunctionOutput.model_validate(data)
            result = parsed_obj.model_dump()
            record["parse_ok"] = True
            record["valid_pair_count"] = len(valid_pairs)
        finally:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        token_usage_update = {}
        if hasattr(raw_msg, "usage_metadata"):
            usage = raw_msg.usage_metadata
            token_usage_update["sampler"] = {"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0)}
        current_usage = state.get("token_usage") or {}
        current_usage.update(token_usage_update)
        return {**state, "sampler_output": result, "token_usage": current_usage, "strict_v2_raw_response_path": str(raw_path)}

    return strict_sampler


def make_strict_prompt_patch(prompt_variant: str):
    def strict_prompt_patch(x_cols, func_names, max_params, describe="", dim=1, previous_attempt_str="", field_names=None):
        return strict_v2_sampler_prompt(describe=describe, previous_attempt_str=previous_attempt_str or "", variant=prompt_variant)

    return strict_prompt_patch


@contextlib.contextmanager
def patched_strict_v2_runtime(problem: str, root: str | Path, isolated_cwd: Path, raw_dir: Path, api_key: str, prompt_variant: str):
    import data_loader
    import evolution
    import main as main_mod
    import prompt as prompt_mod
    import utils

    originals = {
        "cwd": Path.cwd(),
        "data_loader_load_dataframes": data_loader.load_dataframes,
        "data_loader_create_describe": data_loader.create_describe,
        "data_loader_load_raw_grids": data_loader.load_raw_grids,
        "main_load_dataframes": main_mod.load_dataframes,
        "main_create_describe": main_mod.create_describe,
        "main_load_raw_grids": main_mod.load_raw_grids,
        "main_load_pde_params": main_mod._load_pde_params_for_report,
        "evolution_sampler": evolution.evolution_chain.sampler,
        "evolution_prompt": evolution.make_sampler_ODE_prompt,
        "prompt_func": prompt_mod.make_sampler_ODE_prompt,
        "utils_validate": utils.validate_terms,
        "evolution_api_key": evolution.openrouter_api_key,
        "evolution_load_pde_params": evolution.evolution_chain._load_pde_params,
    }

    def load_dataframes(problem_name: str, dim: int = 2):
        return adapter.load_dataframes(problem_name, dim=dim, root=root)

    def create_describe(problem_name: str):
        return adapter.create_describe(problem_name, root=root)

    def load_raw_grids(problem_name: str):
        return adapter.load_raw_grids(problem_name, root=root)

    def load_pde_params(problem_name: str):
        return adapter.pde_params_from_meta(adapter.load_problem_meta(problem_name, root=root))

    data_loader.load_dataframes = load_dataframes
    data_loader.create_describe = create_describe
    data_loader.load_raw_grids = load_raw_grids
    main_mod.load_dataframes = load_dataframes
    main_mod.create_describe = create_describe
    main_mod.load_raw_grids = load_raw_grids
    main_mod._load_pde_params_for_report = load_pde_params
    evolution.evolution_chain._load_pde_params = staticmethod(load_pde_params)
    evolution.evolution_chain.sampler = make_strict_sampler(raw_dir)
    prompt_patch = make_strict_prompt_patch(prompt_variant)
    evolution.make_sampler_ODE_prompt = prompt_patch
    prompt_mod.make_sampler_ODE_prompt = prompt_patch
    utils.validate_terms = validate_terms_for_evolution
    evolution.openrouter_api_key = api_key
    os.environ["OPENROUTER_API_KEY"] = api_key
    isolated_cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(isolated_cwd)
    try:
        yield main_mod
    finally:
        os.chdir(originals["cwd"])
        data_loader.load_dataframes = originals["data_loader_load_dataframes"]
        data_loader.create_describe = originals["data_loader_create_describe"]
        data_loader.load_raw_grids = originals["data_loader_load_raw_grids"]
        main_mod.load_dataframes = originals["main_load_dataframes"]
        main_mod.create_describe = originals["main_create_describe"]
        main_mod.load_raw_grids = originals["main_load_raw_grids"]
        main_mod._load_pde_params_for_report = originals["main_load_pde_params"]
        evolution.evolution_chain._load_pde_params = originals["evolution_load_pde_params"]
        evolution.evolution_chain.sampler = originals["evolution_sampler"]
        evolution.make_sampler_ODE_prompt = originals["evolution_prompt"]
        prompt_mod.make_sampler_ODE_prompt = originals["prompt_func"]
        utils.validate_terms = originals["utils_validate"]
        evolution.openrouter_api_key = originals["evolution_api_key"]


def classify_after_run(problem: str, model: str, root: str | Path, out_dir: Path, error: str | None) -> dict[str, Any]:
    raw_records = []
    for p in sorted((out_dir / "raw_responses").glob(f"{problem}_*.json")):
        try:
            raw_records.append(json.loads(p.read_text(encoding="utf-8")) | {"path": str(p)})
        except Exception:
            pass
    report_candidates = sorted((out_dir / "logs" / problem / safe_model_alias(model)).glob("*/report/final_report.json"))
    final_report = report_candidates[-1] if report_candidates else None
    received = bool(raw_records)
    parsed = any(r.get("parse_ok") for r in raw_records)
    valid = any(int(r.get("valid_pair_count") or 0) > 0 for r in raw_records)
    raw_parse_failure_count = sum(1 for r in raw_records if not r.get("parse_ok"))
    raw_validation_failure_count = sum(len(r.get("validation_errors") or []) for r in raw_records)
    if error:
        status = "runtime_error"
    elif not received:
        status = "runtime_error"
    elif not parsed:
        status = "parse_error"
    elif not valid:
        status = "validation_error"
    elif final_report:
        status = "llm_success"
    else:
        status = "runtime_error"
    return accounting_row(
        problem,
        model,
        root,
        status,
        llm_response_received=received,
        llm_response_parsed=parsed,
        terms_validated=valid,
        used_model_terms=bool(final_report and valid),
        raw_response_path=raw_records[-1]["path"] if raw_records else None,
        final_report_path=str(final_report) if final_report else None,
        error=error,
        raw_response_count=len(raw_records),
        raw_parse_failure_count=raw_parse_failure_count,
        raw_validation_failure_count=raw_validation_failure_count,
    )


def run_problem(problem: str, model: str, root: str | Path, out_dir: Path, api_key: str | None, evolution_num: int, timeout: int, max_retries: int, num_equations: int, max_params: int, prompt_variant: str) -> dict[str, Any]:
    root_path = Path(root)
    if not root_path.is_absolute():
        root_path = (adapter.PROJECT_ROOT / root_path).resolve()
    out_dir = out_dir.resolve()
    adapter.validate_solver_trace_contract(problem, root_path)
    if not api_key:
        return accounting_row(problem, model, root_path, "credential_blocked", error="OPENROUTER_API_KEY/KEY not found")
    error = None
    before = snapshot_tree([out_dir / "logs"])
    try:
        with patched_strict_v2_runtime(problem, root_path, out_dir, out_dir / "raw_responses", api_key, prompt_variant) as main_mod:
            main_mod.main(
                problem_name=problem,
                evolution_num=evolution_num,
                max_params=max_params,
                num_equations=num_equations,
                dim=2,
                sampler_model_name=model,
                timeout=timeout,
                max_retries=max_retries,
                eval_mode="residual",
                use_var_desc=True,
                use_differential_evolution=True,
            )
    except Exception as exc:
        error = repr(exc)
        traceback.print_exc()
    after = snapshot_tree([out_dir / "logs"])
    row = classify_after_run(problem, model, root_path, out_dir, error)
    row["output_audit"] = diff_snapshot(before, after)
    return row


def write_summary(out_dir: Path, rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    summary = {
        "method": "iterative_sr",
        "args": vars(args),
        "model": adapter.DEFAULT_MODEL,
        "phase": args.phase,
        "prompt_variant": args.prompt_variant,
        "result_count": len(rows),
        "status_counts": count_status(rows),
        "rows_path": str(out_dir / "rows.json"),
    }
    write_json(out_dir / "rows.json", rows)
    write_json(out_dir / "summary.json", summary)
    return summary


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description="strict_v2 iterative SR Gemini Flash Lite pilot")
    p.add_argument("--root", default="data/benchmarks/strict_v2")
    p.add_argument("--model", default=adapter.DEFAULT_MODEL)
    p.add_argument("--output-dir", default=None, help="Existing pilot run dir; iterative_sr subdir will be created")
    p.add_argument("--run-id", default=None)
    p.add_argument("--phase", choices=["micro", "eight", "hard", "all"], default="micro")
    p.add_argument("--problems", nargs="*", default=None)
    p.add_argument("--evolution-num", type=int, default=3)
    p.add_argument("--num-equations", type=int, default=3)
    p.add_argument("--max-params", type=int, default=12)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--max-retries", type=int, default=1)
    p.add_argument("--prompt-variant", choices=["base", "shape_v2"], default="base")
    p.add_argument("--resume", action="store_true", help="Resume an existing iterative_sr output directory and skip completed problems")
    return p.parse_args(argv)


def problems_for_phase(phase: str, root: str | Path) -> list[str]:
    if phase == "micro":
        return MICRO_PROBLEMS
    if phase == "eight":
        return adapter.PILOT_PROBLEMS
    if phase == "hard":
        return HARD_PROBLEMS
    if phase == "all":
        return adapter.list_strict_v2_problems(root)
    raise ValueError(f"unknown phase: {phase}")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    enforce_only_model([args.model])
    if args.evolution_num > 3 and args.phase == "micro":
        raise ValueError("micro-pilot evolution_num must be <= 3")
    problems = args.problems or problems_for_phase(args.phase, args.root)
    problems = adapter.list_strict_v2_problems(args.root, pilot_problem_ids=problems)
    if args.output_dir:
        run_dir = Path(args.output_dir)
        if not run_dir.is_absolute():
            run_dir = adapter.PROJECT_ROOT / run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = create_run_dir(run_id=args.run_id)
    out_dir = run_dir / "iterative_sr"
    out_dir.mkdir(parents=True, exist_ok=args.resume)
    write_run_config(run_dir, method="iterative_sr", root=args.root, model=args.model, problems=problems, extra={"phase": args.phase, "evolution_num": args.evolution_num, "prompt_variant": args.prompt_variant})
    api_key = load_key()
    rows: list[dict[str, Any]] = []
    row_path = out_dir / "rows.json"
    if args.resume and row_path.exists():
        try:
            existing = json.loads(row_path.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                rows = existing
        except Exception:
            rows = []
    completed = {str(r.get("problem")) for r in rows if r.get("status") == "llm_success"}
    for problem in problems:
        if args.resume and problem in completed:
            print(f"[iterative_sr] {problem} already complete; skipping", flush=True)
            continue
        print(f"[iterative_sr] {problem} phase={args.phase}", flush=True)
        row = run_problem(problem, args.model, args.root, out_dir, api_key, args.evolution_num, args.timeout, args.max_retries, args.num_equations, args.max_params, args.prompt_variant)
        write_json(out_dir / "results" / f"{problem}.json", row)
        rows = [r for r in rows if r.get("problem") != problem]
        rows.append(row)
        write_summary(out_dir, rows, args)
    summary = write_summary(out_dir, rows, args)
    print(json.dumps(summary, indent=2))
    return {"run_dir": str(run_dir), "summary": summary}


if __name__ == "__main__":
    main()
