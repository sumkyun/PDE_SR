"""Experiment 4: open-source/open-weight LLM sweep for ID_02 Fourier SR.

Runs the same Fourier-only constrained symbolic-regression loop across multiple
OpenRouter model IDs, then evaluates each final f,g by numerically solving the
wave PDE and comparing against ID/OOD datasets.

Example:
    conda run -n pdesr python experiments/05_legacy/id_02_open_llm_sweep/run.py --problem ID_02 \
      --models meta-llama/llama-3.1-8b-instruct qwen/qwen3-32b
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT2_ROOT = PROJECT_ROOT / "experiments" / "2"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXPERIMENT2_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT2_ROOT))
os.chdir(PROJECT_ROOT)

from experiment_utils import (  # noqa: E402
    fourier_basis,
    gt_fourier_coeffs,
    gt_g_from_meta,
    load_problem_meta,
    pde_params_from_meta,
)
from data_loader import load_raw_grids  # noqa: E402
import eval_report  # noqa: E402

DEFAULT_MODELS = [
    # Lightweight comparison set: requested OpenAI/GLM/DeepSeek plus small open-weight baselines.
    # Avoid 32B/70B-class models for this experiment pass.
    "openai/gpt-4o-mini",
    "deepseek/deepseek-v4-flash",
    "z-ai/glm-4.7-flash",
    "qwen/qwen3-8b",
    "meta-llama/llama-3.1-8b-instruct",
]

_FOURIER_RE = re.compile(
    r"""^\s*
        (?:np\.)?(?:sin|cos)
        \(\s*
        (?:(\d+)\s*\*\s*)?
        (?:np\.)?pi
        \s*\*\s*x0
        \s*\)\s*$
    """,
    re.VERBOSE,
)


def parse_args():
    p = argparse.ArgumentParser(description="Experiment 4 open-source LLM sweep")
    p.add_argument("--problem", default=os.environ.get("PDESR_PROBLEM", "ID_02"))
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--evolution-num", type=int, default=50)
    p.add_argument("--num-equations", type=int, default=3)
    p.add_argument("--max-params", type=int, default=12)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--max-retries", type=int, default=2)
    return p.parse_args()


def is_fourier_term(term: str) -> bool:
    return bool(_FOURIER_RE.match(str(term).strip()))


def fourier_only_validate_terms(terms, func_name, dim, max_params):
    if terms == ["1"]:
        return True, ""
    if not terms:
        return False, f"{func_name}: no terms proposed"
    if len(terms) > 8:
        return False, f"{func_name}: too many terms ({len(terms)} > 8)"
    for term in terms:
        if not is_fourier_term(term):
            return False, f"{func_name}: non-Fourier term '{term}' rejected"
    norm = [re.sub(r"\s+", "", str(t)) for t in terms]
    if len(set(norm)) != len(norm):
        return False, f"{func_name}: duplicate Fourier terms not allowed"
    return True, ""


def _extract_json_object(text: str):
    """Extract the first balanced JSON object from a model response string."""
    if not text:
        return None
    text = str(text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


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


def _normalize_sampler_data(data):
    """Normalize loose JSON into the strict sampler schema."""
    if not isinstance(data, dict):
        raise ValueError(f"sampler JSON must be an object, got {type(data).__name__}")
    pairs = data.get("ode_pairs")
    if pairs is None and "f" in data:
        pairs = [data]
    if not isinstance(pairs, list):
        raise ValueError("sampler JSON must contain ode_pairs list")

    normalized = []
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            continue
        terms = pair.get("f") or pair.get("terms") or pair.get("candidate") or []
        if isinstance(terms, str):
            terms = [terms]
        norm_terms = []
        for item in terms:
            if isinstance(item, dict):
                term = item.get("term") or item.get("expression") or item.get("expr")
                reasoning = item.get("reasoning") or item.get("reason") or "Fourier candidate term."
            else:
                term = str(item)
                reasoning = "Fourier candidate term."
            if term:
                norm_terms.append({"term": str(term), "reasoning": str(reasoning)})
        normalized.append({
            "f": norm_terms,
            "pair_reasoning": str(pair.get("pair_reasoning") or f"Candidate {idx + 1}."),
        })
    return {"ode_pairs": normalized}


def _parse_sampler_payloads(payloads, FunctionOutput):
    last_error = None
    for payload in payloads:
        try:
            if isinstance(payload, str):
                payload = _extract_json_object(payload) or payload
                data = json.loads(payload)
            else:
                data = payload
            data = _normalize_sampler_data(data)
            return FunctionOutput.model_validate(data).model_dump()
        except Exception as exc:  # keep trying other raw payload forms
            last_error = exc
    raise ValueError(f"sampler JSON parse failed; error={last_error!r}")


def _coerce_sampler_response(response, FunctionOutput):
    """Handle OpenRouter models that return tool args/text but no parsed object."""
    parsed = response.get("parsed")
    if parsed is not None:
        return parsed.model_dump()

    raw_msg = response.get("raw")
    candidates = []

    tool_calls = getattr(raw_msg, "tool_calls", None) or []
    additional = getattr(raw_msg, "additional_kwargs", None) or {}
    tool_calls.extend(additional.get("tool_calls") or [])
    for call in tool_calls:
        args = None
        if isinstance(call, dict):
            args = call.get("args")
            if args is None:
                args = (call.get("function") or {}).get("arguments")
        else:
            args = getattr(call, "args", None)
        if isinstance(args, str):
            candidates.append(args)
        elif args is not None:
            candidates.append(json.dumps(args))

    raw_content = _raw_model_content(raw_msg)
    json_obj = _extract_json_object(raw_content)
    if json_obj:
        candidates.append(json_obj)

    try:
        return _parse_sampler_payloads(candidates, FunctionOutput)
    except Exception as exc:
        raise ValueError(f"structured output parse failed; raw={raw_content[:500]!r}; error={exc!r}") from exc


_FOURIER_PROMPT = """You are discovering the UNKNOWN forcing term f(x0) of a KNOWN PDE.

# System
{describe}

{previous_attempt}
# Rules (STRICT)
- Propose terms for f ONLY (g is a constant, found automatically).
- Propose ONLY pure Fourier modes: np.sin(k*np.pi*x0) or np.cos(k*np.pi*x0),
  where k is a positive integer (1, 2, 3, 4, ...).
- ABSOLUTELY NO other term types: no x0, no polynomials, no constant, no products,
  no exp/log, no numeric coefficients.
- Terms WITHOUT coefficients; the system attaches one trainable coefficient to each.
- Propose BETWEEN 2 AND 8 terms; do not return an empty f list.
- A strong candidate covers sin/cos for k=1..4.
- Use variable x0 only. Use `import numpy as np` and np.pi.
- Use very short reasoning strings only: "basis". No long explanations.
- Differ from previous attempts by changing selected Fourier modes.

# Required structured shape
Return ONLY compact valid JSON. Do not use markdown fences. Do not add commentary outside JSON.
Return exactly 3 ode_pairs. Each candidate MUST contain key f as a non-empty list of objects:
{{"ode_pairs":[{{"f":[{{"term":"np.sin(np.pi*x0)","reasoning":"basis"}},{{"term":"np.cos(np.pi*x0)","reasoning":"basis"}}],"pair_reasoning":"..."}}]}}

# Example
{example_section}
"""


def install_fourier_patches(problem: str):
    import utils
    import prompt as prompt_mod
    import data_loader as dl_mod

    orig_create_describe = dl_mod.create_describe

    def fourier_make_prompt(
        x_cols,
        func_names,
        max_params,
        describe="",
        dim=1,
        previous_attempt_str="",
        field_names=None,
    ):
        if not field_names:
            field_names = [f"x{i}_t" for i in range(dim)]
        example_section = prompt_mod._example_section(field_names)
        return _FOURIER_PROMPT.format(
            describe=describe,
            previous_attempt=previous_attempt_str or "",
            example_section=example_section,
        )

    def fourier_create_describe(problem_name):
        base = orig_create_describe(problem_name)
        return base + (
            "\n\nIMPORTANT: f(x0) is a sum of pure Fourier modes only. Propose ONLY "
            "np.sin(k*np.pi*x0) and np.cos(k*np.pi*x0), up to 8 terms."
        )

    utils.validate_terms = fourier_only_validate_terms
    prompt_mod.make_sampler_ODE_prompt = fourier_make_prompt
    dl_mod.create_describe = fourier_create_describe

    # Patch modules that imported these names directly.
    import evolution
    import main as main_mod
    from langchain_core.messages import HumanMessage
    from with_structured_output import create_function_output_class

    def robust_sampler(self, state):
        """Sampler using raw JSON first, avoiding fragile provider structured parsing."""
        message = HumanMessage(content=[{"type": "text", "text": state["sampler_prompt"]}])
        FunctionOutput = create_function_output_class(
            dim=self.dim,
            num_equations=self.num_equations,
            max_params=self.max_params,
            field_names=self.llm_field_names,
        )
        raw_msg = self.llm.invoke([message])
        payloads = []
        tool_calls = getattr(raw_msg, "tool_calls", None) or []
        additional = getattr(raw_msg, "additional_kwargs", None) or {}
        tool_calls.extend(additional.get("tool_calls") or [])
        for call in tool_calls:
            if isinstance(call, dict):
                args = call.get("args")
                if args is None:
                    args = (call.get("function") or {}).get("arguments")
            else:
                args = getattr(call, "args", None)
            if args is not None:
                payloads.append(args)
        payloads.append(_raw_model_content(raw_msg))
        result = _parse_sampler_payloads(payloads, FunctionOutput)

        token_usage_update = {}
        if hasattr(raw_msg, "usage_metadata"):
            usage = raw_msg.usage_metadata
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            evolution.LOGGER.info(
                "[Sampler Token Usage] Input: %s, Output: %s",
                input_tokens,
                output_tokens,
            )
            token_usage_update["sampler"] = {
                "input": input_tokens,
                "output": output_tokens,
            }

        current_usage = state.get("token_usage") or {}
        current_usage.update(token_usage_update)
        return {**state, "sampler_output": result, "token_usage": current_usage}

    evolution.validate_terms = fourier_only_validate_terms
    evolution.make_sampler_ODE_prompt = fourier_make_prompt
    evolution.evolution_chain.sampler = evolution.safe_node(robust_sampler)
    main_mod.create_describe = fourier_create_describe
    return main_mod


def safe_model_name(model_id: str) -> str:
    return model_id.replace("/", "_")


def newest_report(problem: str, model_id: str):
    pattern = PROJECT_ROOT / "logs" / problem / safe_model_name(model_id) / "*" / "report" / "final_report.json"
    reports = glob.glob(str(pattern))
    if not reports:
        return None
    return max(reports, key=os.path.getmtime)


def evaluate_report(report_path: str, problem: str, model_id: str, meta, raw, params):
    report = json.loads(Path(report_path).read_text())
    f_code = report.get("best_code_per_dim", {}).get("x0_t")
    f_params = report.get("best_params_per_dim", {}).get("x0_t") or []
    g_params = report.get("best_params_per_dim", {}).get("x1_t") or []
    g = float(g_params[0]) if g_params else float("nan")

    # The Fourier-only prompt makes f linear in the canonical basis, so project
    # the executable f onto the canonical basis on the dataset grid.
    from utils import make_function_from_code

    func = make_function_from_code(f_code, "x0_t")
    xs = raw["ood"][1]
    x1 = np.zeros_like(xs)
    f_ood_direct = np.asarray(func(xs, x1, np.asarray(f_params, dtype=float)), dtype=float)
    coeffs, *_ = np.linalg.lstsq(fourier_basis(xs), f_ood_direct, rcond=None)

    gt_coeffs = gt_fourier_coeffs(meta)
    coeff_rmse = float(np.sqrt(np.mean((coeffs - gt_coeffs) ** 2)))

    f_id = fourier_basis(raw["in_dist"][1]) @ coeffs
    f_ood = fourier_basis(raw["ood"][1]) @ coeffs
    id_nmse = eval_report.compute_ood_nmse(f_id, g, raw["in_dist"], params)
    ood_nmse = eval_report.compute_ood_nmse(f_ood, g, raw["ood"], params)

    return {
        "problem": problem,
        "model": model_id,
        "report_path": report_path,
        "ran_ok": True,
        "f_code": f_code,
        "f_params": [float(x) for x in f_params],
        "g": g,
        "gt_g": gt_g_from_meta(meta),
        "recovered_coeffs": [float(x) for x in coeffs],
        "gt_coeffs": [float(x) for x in gt_coeffs],
        "coeff_rmse": coeff_rmse,
        "dataset_nmse": {
            "in_dist": id_nmse,
            "ood": ood_nmse,
        },
    }


def main():
    args = parse_args()
    key = dotenv_values(PROJECT_ROOT / ".env").get("KEY")
    if key:
        os.environ["OPENROUTER_API_KEY"] = key

    meta = load_problem_meta(args.problem)
    params = pde_params_from_meta(meta)
    raw = load_raw_grids(args.problem)
    main_mod = install_fourier_patches(args.problem)

    out_dir = Path(__file__).resolve().parent
    results = []
    for model in args.models:
        started = time.time()
        print(f"\n===== Experiment 4 model: {model} =====")
        result = {
            "problem": args.problem,
            "model": model,
            "ran_ok": False,
            "error": None,
        }
        try:
            main_mod.main(
                problem_name=args.problem,
                evolution_num=args.evolution_num,
                max_params=args.max_params,
                num_equations=args.num_equations,
                dim=2,
                sampler_model_name=model,
                timeout=args.timeout,
                max_retries=args.max_retries,
            )
            report = newest_report(args.problem, model)
            if report is None:
                raise RuntimeError("final_report.json not found")
            result = evaluate_report(report, args.problem, model, meta, raw, params)
        except Exception as exc:
            result["error"] = repr(exc)
            traceback.print_exc()
        result["elapsed_sec"] = time.time() - started
        result_path = out_dir / f"result_{args.problem}_{safe_model_name(model)}.json"
        result_path.write_text(json.dumps(result, indent=2))
        results.append(result)
        print(json.dumps({
            "model": model,
            "ran_ok": result.get("ran_ok"),
            "coeff_rmse": result.get("coeff_rmse"),
            "id_nmse": (result.get("dataset_nmse") or {}).get("in_dist"),
            "ood_nmse": (result.get("dataset_nmse") or {}).get("ood"),
            "error": result.get("error"),
            "result_path": str(result_path),
        }, indent=2))

    summary = {
        "problem": args.problem,
        "models": args.models,
        "evolution_num": args.evolution_num,
        "num_equations": args.num_equations,
        "results": results,
    }
    summary_path = out_dir / f"summary_{args.problem}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\nSUMMARY_JSON", summary_path)
    print(json.dumps(summary, indent=2)[:4000])


if __name__ == "__main__":
    main()
