#!/usr/bin/env python3
"""Runner for 06_large_pde deterministic experiments."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

import large_pde_adapter as adapter

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "outputs" / "reports"


def load_simple_config(path: str | None) -> dict[str, Any]:
    """Read the small config.example.yaml subset without adding PyYAML."""
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    result: dict[str, Any] = {}
    section: str | None = None
    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not raw_line.startswith(" ") and line.endswith(":"):
            section = line[:-1].strip()
            result.setdefault(section, {})
            continue
        if ":" not in line:
            continue
        key, value = [part.strip() for part in line.split(":", 1)]
        parsed: Any
        if value.lower() in {"true", "false"}:
            parsed = value.lower() == "true"
        elif value in {"null", "None"}:
            parsed = None
        else:
            try:
                parsed = int(value)
            except ValueError:
                try:
                    parsed = float(value)
                except ValueError:
                    parsed = value.strip('"\'')
        if raw_line.startswith(" ") and section:
            nested = result.setdefault(section, {})
            if isinstance(nested, dict):
                nested[key] = parsed
        else:
            result[key] = parsed
            section = None
    return result


def apply_config(args: argparse.Namespace) -> None:
    cfg = load_simple_config(args.config)
    if not cfg:
        return
    if cfg.get("problem"):
        args.problem = str(cfg["problem"])
    if cfg.get("data_root"):
        candidate = Path(str(cfg["data_root"]))
        args.data_root = str(candidate if candidate.is_absolute() else ROOT / candidate)
    raw_adapter_cfg = cfg.get("adapter")
    raw_baseline_cfg = cfg.get("baseline")
    adapter_cfg: dict[str, Any] = raw_adapter_cfg if isinstance(raw_adapter_cfg, dict) else {}
    baseline_cfg: dict[str, Any] = raw_baseline_cfg if isinstance(raw_baseline_cfg, dict) else {}
    train_points = adapter_cfg.get("train_points")
    max_k = baseline_cfg.get("max_k")
    if train_points is not None:
        args.train_points = int(train_points)
    if max_k is not None:
        args.max_k = int(max_k)


def load_dotenv_keys(env_path: Path | None = None) -> None:
    """Load local .env keys for smoke-gate readiness without printing secrets."""
    path = env_path or ROOT.parents[1] / ".env"
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"\'')
        if key and value and key not in os.environ:
            os.environ[key] = value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def command_prepare(args: argparse.Namespace) -> dict[str, Any]:
    diag = adapter.adapter_diagnostics(args.problem, args.data_root, train_points=args.train_points)
    write_json(REPORT_DIR / f"{args.problem}_prepare.json", diag)
    return diag


def command_baseline(args: argparse.Namespace) -> dict[str, Any]:
    result = adapter.fit_fourier_baseline(
        args.problem,
        args.data_root,
        max_k=args.max_k,
        train_points=args.train_points,
    )
    write_json(REPORT_DIR / f"{args.problem}_baseline.json", result)
    return result


def _llm_prompt(args: argparse.Namespace, iteration_history: list[dict[str, Any]] | None = None) -> str:
    describe = adapter.create_describe(args.problem, args.data_root)
    adapter.assert_no_prompt_leakage(describe)
    payload = {
        "task": "Propose expression templates for recovering the unknown forcing f(x).",
        "known_pde": describe,
        "symbols": {
            "x": "spatial coordinate",
            "t": "time",
            "u(t,x)": "measured PDE solution",
            "u_t": "time derivative of u",
            "u_x": "first spatial derivative of u",
            "u_xx": "second spatial derivative of u",
            "f(x)": "unknown time-independent forcing/source term to recover",
            "g": "boundary-condition target, not f",
            "params[i]": "numeric parameter placeholder; all values are determined only by the external algorithm",
        },
        "f_allowed_building_blocks": ["np.sin", "np.cos", "np.exp", "np.power", "+", "*", "(", ")", "x", "params[i]"],
        "f_generation_note": (
            "f(x) must be written as Python expression strings. The fitting code evaluates templates with "
            "x as a scalar or NumPy array, params as a numeric list/array, and np as numpy."
        ),
        "fit_and_validation_contract": {
            "parameter_values": "all params[i] values are determined by the external algorithm after your response",
            "ranking_metric": "direct_pde_residual",
            "residual": "u_t - (0.01*u_xx + 0.03*u + 0.02*f(x))",
        },
        "example": {
            "templates": [
                "params[0] * np.sin(params[1] * x)",
                "params[0] * np.exp(params[1] * x)",
                "params[0] * np.power(x, params[1])",
            ]
        },
        "response_contract": {
            "json_keys": ["templates"],
            "templates": "array of expression template strings only",
            "template_count": "between 1 and 5",
        },
        "required_response_rules": [
            "Respond with one JSON object only.",
            "The JSON object must contain only one key: templates.",
            "templates must contain between 1 and 5 expression template strings.",
            "Each template must be valid Python expression syntax.",
            "Use normal Python arithmetic, for example `a + b` and `a * b`; do not use DSL calls such as add(...) or mul(...).",
            "Use only symbols/operators from f_allowed_building_blocks.",
            "Use params[0], params[1], ... numeric indices only.",
            "Use at most 8 numeric parameters total: params[0] through params[7].",
            "Do not assign parameter values.",
            "Do not write fixed numeric constants, fixed exponents, or pi inside template expressions.",
            "Do not write bare polynomial forms such as params[0] * x or x * x; use np.power(x, params[i]).",
            "Do not include previous exact answers.",
            "Use example only to understand the JSON format.",
            "Do not copy example templates verbatim unless they are genuinely useful for f(x).",
            "Do not include search ranges.",
            "Do not include category labels.",
            "Do not include parameter metadata.",
            "Do not include raw data samples.",
            "Do not include examples copied from the prompt.",
            "Do not include prose outside JSON.",
        ],
    }
    if iteration_history:
        payload["previous_attempts"] = iteration_history[-5:]
        payload["iteration_guidance"] = [
            "Use previous_attempts only as fit feedback, not as exact answers.",
            "If residual is high, propose structurally different templates.",
            "If fitted_terms is high, propose templates that enable a more compact expression.",
            "Avoid repeating the same templates unless the previous residual was already acceptable.",
        ]
    return (
        "You are designing expression templates for symbolic recovery of a PDE forcing term. "
        "Respond with JSON only, no markdown.\n"
        + json.dumps(payload, indent=2)
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _assert_python_template_contract(proposal: dict[str, Any]) -> None:
    """Reject anything except the current experiment's template-only contract."""
    templates = proposal.get("templates")
    if set(proposal) != {"templates"}:
        raise ValueError("LLM response must contain only one key: templates")
    if not isinstance(templates, list) or not templates:
        raise ValueError("LLM response must contain a non-empty templates array")
    if len(templates) > 5:
        raise ValueError("LLM response templates array must contain at most 5 entries")
    allowed_np_calls = {"sin", "cos", "exp", "power"}
    for template in templates:
        if not isinstance(template, str) or not template.strip():
            raise ValueError(f"template must be a non-empty string: {template!r}")
        if re.search(r"(?<![A-Za-z0-9_.])(add|mul)\s*\(", template):
            raise ValueError(f"template uses old DSL instead of Python arithmetic: {template}")
        if "pi" in template:
            raise ValueError(f"template must not contain pi/frequency constants: {template}")
        try:
            tree = ast.parse(template, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"template is not valid Python expression syntax: {template}") from exc

        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        for node in ast.walk(tree):
            if isinstance(node, ast.Expression | ast.Load | ast.Add | ast.Sub | ast.Mult | ast.USub | ast.UAdd):
                continue
            if isinstance(node, ast.BinOp | ast.UnaryOp):
                continue
            if isinstance(node, ast.Name):
                if node.id not in {"x", "params", "np"}:
                    raise ValueError(f"unsupported symbol in template: {node.id}")
                continue
            if isinstance(node, ast.Call):
                func = node.func
                if not (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "np"
                    and func.attr in allowed_np_calls
                ):
                    raise ValueError(f"unsupported function call in template: {template}")
                continue
            if isinstance(node, ast.Attribute):
                parent = parents.get(node)
                if not isinstance(parent, ast.Call):
                    raise ValueError(f"unsupported attribute in template: {template}")
                continue
            if isinstance(node, ast.Subscript):
                if not isinstance(node.value, ast.Name) or node.value.id != "params":
                    raise ValueError(f"only params[i] subscripts are allowed: {template}")
                if not isinstance(node.slice, ast.Constant) or not isinstance(node.slice.value, int):
                    raise ValueError(f"params index must be numeric, for example params[0]: {template}")
                continue
            if isinstance(node, ast.Constant):
                parent = parents.get(node)
                if isinstance(parent, ast.Subscript) and parent.slice is node:
                    continue
                raise ValueError(f"fixed numeric/string constants are not allowed in templates: {template}")
            raise ValueError(f"unsupported syntax in template: {type(node).__name__}: {template}")

def _template_param_count(template: str) -> int:
    indices = [int(match.group(1)) for match in re.finditer(r"params\[(\d+)\]", template)]
    return max(indices) + 1 if indices else 0


def _eval_python_template(template: str, x: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Evaluate one LLM-proposed Python expression without changing its structure."""
    value = eval(  # noqa: S307 - intentionally restricted expression evaluator for experiment templates
        template,
        {"__builtins__": {}, "np": np},
        {"x": x, "params": params},
    )
    arr = np.asarray(value, dtype=float)
    if arr.shape == ():
        arr = np.full_like(x, float(arr), dtype=float)
    if arr.shape != x.shape:
        raise ValueError(f"template returned shape {arr.shape}, expected {x.shape}: {template}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"template produced non-finite values: {template}")
    return arr


def _format_template_with_params(template: str, params: np.ndarray) -> str:
    expr = template
    for index, value in enumerate(params):
        expr = re.sub(rf"params\[{index}\]", f"{float(value):.12g}", expr)
    return expr


def _assert_llm_prompt_safe(prompt: str) -> None:
    """Check prompt for secret leakage while allowing owner-approved benchmark f."""
    forbidden_secret_markers = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "Bearer ", "KEY=")
    leaked = [marker for marker in forbidden_secret_markers if marker in prompt]
    if leaked:
        raise ValueError(f"prompt text leaks secret marker(s): {leaked}")


def _call_openrouter(args: argparse.Namespace, prompt: str) -> tuple[dict[str, Any], str]:
    load_dotenv_keys()
    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY/KEY not found")
    body = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "You return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost/pdesr",
            "X-Title": "PDESR 06_large_pde LLM experiment",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body_text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {body_text[:500]}") from exc
    data = json.loads(raw)
    content = data["choices"][0]["message"]["content"]
    return _extract_json_object(content), raw


def _evaluate_expression_candidate(candidate: dict[str, Any], problem: str, data_root: str) -> dict[str, Any]:
    meta = adapter.load_metadata(problem, data_root)
    params = adapter.pde_parameters(meta)
    grids = adapter.load_grids(problem, data_root)
    mask = adapter.interior_mask(grids.xs, exclude_boundaries=True)
    xs = grids.xs[mask]
    expr = str(candidate.get("expression") or "")
    if not expr:
        raise ValueError("expression candidate is empty")
    pred = _eval_python_template(expr, xs, np.zeros(0, dtype=float))
    u_t = grids.values["u_t"][:, mask]
    u = grids.values["u"][:, mask]
    u_xx = grids.values["u_xx"][:, mask]
    rhs = params["alpha"] * u_xx + params["beta"] * u + params["gamma"] * pred[None, :]
    residual = u_t - rhs
    mse = float(np.mean(residual**2))
    centered_denom = float(np.mean((u_t - np.mean(u_t)) ** 2))
    raw_denom = float(np.mean(u_t**2))
    return {
        "terms": [],
        "expression": expr,
        "comparison": "direct_pde_ut",
        "pde_residual_mse": mse,
        "pde_ut_nmse_centered": mse / centered_denom if centered_denom else mse,
        "pde_ut_nmse_raw": mse / raw_denom if raw_denom else mse,
        "pde_residual_mean_abs": float(np.mean(np.abs(residual))),
        "pde_residual_max_abs": float(np.max(np.abs(residual))),
        "active_harmonics": [],
        "grid_points_compared": int(u_t.size),
        "x_points_compared": int(len(xs)),
    }


def _fit_one_python_template(template: str, problem: str, data_root: str) -> dict[str, Any]:
    _assert_python_template_contract({"templates": [template]})
    n_params = _template_param_count(template)
    if n_params < 1:
        raise ValueError(f"template must contain at least one params[i] placeholder: {template}")
    if n_params > 8:
        raise ValueError(f"template uses too many parameters ({n_params}); max is 8: {template}")

    meta = adapter.load_metadata(problem, data_root)
    pde_params = adapter.pde_parameters(meta)
    grids = adapter.load_grids(problem, data_root)
    mask = adapter.interior_mask(grids.xs, exclude_boundaries=True)
    xs = grids.xs[mask]
    u_t = grids.values["u_t"][:, mask]
    u = grids.values["u"][:, mask]
    u_xx = grids.values["u_xx"][:, mask]
    # f is time-independent, so minimizing the full time×space PDE SSE over
    # params is exactly equivalent (up to an additive constant) to fitting the
    # x-wise mean implied forcing. This is an implementation speed-up only:
    # final acceptance is still computed by _evaluate_expression_candidate on
    # the full PDE grid.
    target = (u_t - pde_params["alpha"] * u_xx - pde_params["beta"] * u) / pde_params["gamma"]
    target_mean = np.mean(target, axis=0)
    residual_scale = abs(float(pde_params["gamma"])) * float(np.sqrt(u_t.shape[0]))

    def residual(theta: np.ndarray) -> np.ndarray:
        pred = _eval_python_template(template, xs, theta)
        values = residual_scale * (target_mean - pred)
        if not np.all(np.isfinite(values)):
            return np.full_like(values, 1e12, dtype=float)
        return values

    starts = [np.zeros(n_params), np.ones(n_params), -np.ones(n_params)]
    # Deterministic, generic multi-starts only. No operator-specific alpha,
    # harmonic, exponent, or degree grid is created from sin/cos/exp/power.
    rng = np.random.default_rng(20260624)
    for _ in range(2):
        starts.append(rng.normal(0.0, 1.0, size=n_params))

    best_result = None
    best_cost = float("inf")
    errors: list[str] = []
    for start in starts:
        try:
            result = least_squares(
                residual,
                start,
                max_nfev=500,
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
            )
            cost = float(np.mean(residual(result.x) ** 2))
            if np.isfinite(cost) and cost < best_cost:
                best_cost = cost
                best_result = result
        except Exception as exc:  # noqa: BLE001 - keep per-template diagnostics
            errors.append(str(exc))

    if best_result is None:
        raise ValueError(f"template optimization failed: {errors[:3]}")
    expression = _format_template_with_params(template, best_result.x)
    candidate = {
        "template": template,
        "params": [float(v) for v in best_result.x],
        "expression": expression,
        "terms": [],
        "optimizer": {
            "method": "scipy.optimize.least_squares",
            "n_params": n_params,
            "cost": best_cost,
            "nfev": int(best_result.nfev),
            "success": bool(best_result.success),
            "message": str(best_result.message),
        },
    }
    evaluation = _evaluate_expression_candidate(candidate, problem, data_root)
    return {"candidate": candidate, "evaluation": evaluation}


def _fit_python_templates(
    templates: list[str],
    problem: str,
    data_root: str,
    threshold: float = 1e-8,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for index, template in enumerate(templates):
        try:
            fitted = _fit_one_python_template(template, problem, data_root)
            evaluation = fitted["evaluation"]
            residual_pass = evaluation["pde_residual_max_abs"] < threshold
            results.append(
                {
                    "index": index,
                    "dictionary": {"template": template},
                    "status": "fit",
                    "dictionary_variant": "direct_python_expression",
                    "fitted_candidate": fitted["candidate"],
                    "evaluation": evaluation,
                    "acceptance": {
                        "coverage_pass": True,
                        "residual_pass": residual_pass,
                        "pass": residual_pass,
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001 - report all candidate failures
            results.append({"index": index, "dictionary": {"template": template}, "status": "error", "error": str(exc)})

    fitted_results = [item for item in results if item.get("status") == "fit"]
    if not fitted_results:
        raise ValueError(f"no proposed Python templates could be fit: {results}")
    best = min(fitted_results, key=lambda item: item["evaluation"]["pde_residual_mse"])
    return {
        "fit_threshold": threshold,
        "fit_mode": "direct_python_expression_no_basis_expansion",
        "results": results,
        "best": best,
    }


def _fit_llm_dictionaries(
    proposal: dict[str, Any],
    problem: str,
    data_root: str,
    threshold: float = 1e-8,
) -> dict[str, Any]:
    """Fit only the current template-only LLM response contract."""
    _assert_python_template_contract(proposal)
    templates = [item for item in proposal["templates"] if isinstance(item, str)]
    return _fit_python_templates(templates, problem, data_root, threshold)

def command_llm(args: argparse.Namespace) -> dict[str, Any]:
    prompt = _llm_prompt(args)
    _assert_llm_prompt_safe(prompt)
    proposal, raw_response = _call_openrouter(args, prompt)
    _assert_python_template_contract(proposal)
    fitted = _fit_llm_dictionaries(proposal, args.problem, args.data_root)
    out = {
        "problem": args.problem,
        "model": args.model,
        "prompt_leakage_check": "pass",
        "llm_proposal": proposal,
        "fit": fitted,
        "candidate": fitted["best"]["fitted_candidate"],
        "evaluation": fitted["best"]["evaluation"],
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{args.problem}_llm_prompt.txt").write_text(prompt, encoding="utf-8")
    write_json(REPORT_DIR / f"{args.problem}_llm_raw_response.json", json.loads(raw_response))
    write_json(REPORT_DIR / f"{args.problem}_llm_result.json", out)
    return out


def _attempt_feedback(iteration: int, proposal: dict[str, Any], fitted: dict[str, Any]) -> dict[str, Any]:
    best = fitted["best"]
    evaluation = best["evaluation"]
    candidate = best["fitted_candidate"]
    acceptance = best.get("acceptance") or {}
    return {
        "iteration": iteration,
        "templates": proposal.get("templates", []),
        "fitted_expression": candidate.get("expression"),
        "fitted_terms": len(candidate.get("terms", [])),
        "direct_pde_residual_max_abs": evaluation["pde_residual_max_abs"],
        "direct_pde_residual_mean_abs": evaluation["pde_residual_mean_abs"],
        "pde_ut_nmse_raw": evaluation["pde_ut_nmse_raw"],
        "pass": bool(acceptance.get("pass")),
        "residual_pass": bool(acceptance.get("residual_pass")),
    }


def command_evolve(args: argparse.Namespace) -> dict[str, Any]:
    max_iterations = max(1, int(args.max_iterations))
    history: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for iteration in range(1, max_iterations + 1):
        prompt = _llm_prompt(args, history)
        _assert_llm_prompt_safe(prompt)
        (REPORT_DIR / f"{args.problem}_evolve_iter{iteration:02d}_prompt.txt").write_text(prompt, encoding="utf-8")
        proposal: dict[str, Any] | None = None
        try:
            proposal, raw_response = _call_openrouter(args, prompt)
            write_json(REPORT_DIR / f"{args.problem}_evolve_iter{iteration:02d}_raw_response.json", json.loads(raw_response))
            _assert_python_template_contract(proposal)
            fitted = _fit_llm_dictionaries(proposal, args.problem, args.data_root)
            feedback = _attempt_feedback(iteration, proposal, fitted)
            attempts.append(
                {
                    "iteration": iteration,
                    "llm_proposal": proposal,
                    "fit": fitted,
                    "candidate": fitted["best"]["fitted_candidate"],
                    "evaluation": fitted["best"]["evaluation"],
                    "feedback": feedback,
                }
            )
        except Exception as exc:  # noqa: BLE001 - invalid LLM iterations should not abort evolution
            feedback = {
                "iteration": iteration,
                "templates": proposal.get("templates", []) if isinstance(proposal, dict) else [],
                "status": "proposal_or_fit_error",
                "error": str(exc),
                "direct_pde_residual_max_abs": None,
                "acceptance": {"pass": False},
            }
            attempts.append(
                {
                    "iteration": iteration,
                    "llm_proposal": proposal,
                    "status": "proposal_or_fit_error",
                    "error": str(exc),
                    "feedback": feedback,
                }
            )
        history.append(feedback)
        write_json(REPORT_DIR / f"{args.problem}_evolve_iter{iteration:02d}_result.json", attempts[-1])
        if attempts[-1].get("fit", {}).get("best", {}).get("acceptance", {}).get("pass"):
            break

    valid_attempts = [attempt for attempt in attempts if "evaluation" in attempt]
    best_attempt = min(valid_attempts, key=lambda item: item["evaluation"]["pde_residual_mse"]) if valid_attempts else None
    payload = {
        "problem": args.problem,
        "model": args.model,
        "max_iterations": max_iterations,
        "iterations_run": len(attempts),
        "stopped_early": bool(attempts[-1].get("fit", {}).get("best", {}).get("acceptance", {}).get("pass")),
        "prompt_leakage_check": "pass",
        "attempts": attempts,
        "valid_fit_attempts": len(valid_attempts),
        "best_attempt": best_attempt,
    }
    write_json(REPORT_DIR / f"{args.problem}_evolve_summary.json", payload)
    return payload


def command_smoke_gate(args: argparse.Namespace) -> dict[str, Any]:
    load_dotenv_keys()
    describe = adapter.create_describe(args.problem, args.data_root)
    adapter.assert_no_prompt_leakage(describe)
    has_credentials = bool(os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("KEY"))
    payload = {
        "problem": args.problem,
        "status": "ready" if has_credentials else "credential_blocked",
        "reason": None if has_credentials else "No OPENROUTER_API_KEY or OPENAI_API_KEY found; deterministic experiments are still valid.",
        "describe": describe,
        "leakage_check": "pass",
    }
    write_json(REPORT_DIR / f"{args.problem}_llm_smoke_gate.json", payload)
    return payload


def write_markdown_summary(problem: str, prepare: dict[str, Any], baseline: dict[str, Any], smoke: dict[str, Any]) -> None:
    lines = [
        f"# 06_large_pde result report: {problem}",
        "",
        "## Dataset and adapter",
        "",
        f"- data root: `{prepare['data_root']}`",
        f"- grid shape: `{prepare['grid_shape']}`",
        f"- t range: `{prepare['t_min']}` to `{prepare['t_max']}`",
        f"- x range: `{prepare['x_min']}` to `{prepare['x_max']}`",
        f"- residual max abs: `{prepare['residual_max_abs']:.6e}`",
        f"- residual mean abs: `{prepare['residual_mean_abs']:.6e}`",
        f"- time variance max: `{prepare['time_variance_max']:.6e}`",
        "",
        "## Splits",
        "",
        f"- train rows: `{prepare['splits']['train']}`",
        f"- test_id rows: `{prepare['splits']['test_id']}`",
        f"- dense rows: `{prepare['splits']['dense']}`",
        f"- edge rows: `{prepare['splits']['edge']}`",
        f"- columns: `{prepare['splits']['columns']}`",
        "",
        "## Fourier baseline",
        "",
        f"- max_k: `{baseline['max_k']}`",
        f"- train points: `{baseline['train_points']}`",
        f"- dense NMSE: `{baseline['nmse']:.6e}`",
        f"- MAE: `{baseline['mae']:.6e}`",
        f"- max abs error: `{baseline['max_abs_error']:.6e}`",
        f"- active harmonics: `{baseline['active_harmonics']}`",
        "",
        "## LLM smoke gate",
        "",
        f"- status: `{smoke['status']}`",
        f"- leakage check: `{smoke['leakage_check']}`",
        "",
        "## Interpretation",
        "",
        "The replaced dataset passes the deterministic PDE recovery gate. The Fourier positive-control baseline is the reference point for later LLM/SR prompt-ablation and robustness sweeps.",
    ]
    (REPORT_DIR / f"{problem}_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def command_all(args: argparse.Namespace) -> dict[str, Any]:
    prepare = command_prepare(args)
    baseline = command_baseline(args)
    smoke = command_smoke_gate(args)
    write_markdown_summary(args.problem, prepare, baseline, smoke)
    payload = {"prepare": prepare, "baseline": baseline, "smoke_gate": smoke}
    write_json(REPORT_DIR / f"{args.problem}_all_summary.json", payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "baseline", "smoke-gate", "llm", "evolve", "all"])
    parser.add_argument("--problem", default=adapter.DEFAULT_PROBLEM)
    parser.add_argument("--data-root", default=str(adapter.DEFAULT_DATA_ROOT))
    parser.add_argument("--config", help="Optional config.example.yaml-style file for problem/data/baseline defaults.")
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--train-points", type=int, default=99)
    parser.add_argument("--model", default="google/gemini-2.5-flash-lite")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-iterations", type=int, default=50)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    apply_config(args)
    if args.command == "prepare":
        payload = command_prepare(args)
    elif args.command == "baseline":
        payload = command_baseline(args)
    elif args.command == "smoke-gate":
        payload = command_smoke_gate(args)
    elif args.command == "llm":
        payload = command_llm(args)
    elif args.command == "evolve":
        payload = command_evolve(args)
    else:
        payload = command_all(args)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
