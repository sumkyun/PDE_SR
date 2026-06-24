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


def _llm_sample_payload(problem: str, data_root: str, n_points: int) -> list[dict[str, float]]:
    """Return existing PDE data rows for prompting.

    The prompt intentionally does not contain a precomputed ``f`` column. The
    model sees the PDE contract plus measured ``u``, ``u_t`` and ``u_xx`` rows,
    then proposes ``f(x)``. Evaluation later plugs that proposal back into the
    PDE and compares directly against the measured ``u_t`` grid.
    """
    grids = adapter.load_grids(problem, data_root)
    xs_mask = adapter.interior_mask(grids.xs, exclude_boundaries=True)
    xs = grids.xs[xs_mask]
    x_indices_local = np.linspace(0, len(xs) - 1, min(n_points, len(xs)), dtype=int)
    x_indices = np.flatnonzero(xs_mask)[x_indices_local]
    time_index = len(grids.times) // 2
    return [
        {
            "x": float(grids.xs[idx]),
            "t": float(grids.times[time_index]),
            "u": float(grids.values["u"][time_index, idx]),
            "u_t": float(grids.values["u_t"][time_index, idx]),
            "u_xx": float(grids.values["u_xx"][time_index, idx]),
        }
        for idx in x_indices
    ]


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
            "Do not write fixed numeric constants, fixed exponents, pi, or harmonic multipliers inside template expressions.",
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


def _historical_best_payload(problem: str, data_root: str) -> dict[str, Any]:
    """Return the owner-approved best prior result as a development benchmark."""
    meta = adapter.load_metadata(problem, data_root)
    rec = adapter.recover_forcing(problem, data_root)
    return {
        "purpose": "development benchmark intentionally supplied by the experiment owner",
        "comparison": "direct_pde_ut",
        "best_known_pde_residual_max_abs": float(np.max(np.abs(rec.residual))),
        "best_known_pde_residual_mean_abs": float(np.mean(np.abs(rec.residual))),
        "best_known_f_expression": (meta.get("f") or meta.get("forcing_term") or {}).get("python"),
        "instruction": "Use this previous best f expression as a benchmark/reference for proposing stronger dictionaries.",
    }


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
    """Reject non-Python template syntaxes before fitting.

    The LLM should return strings that can be dropped into Python/NumPy code.
    We still fit parameters externally, but the template text itself must not
    be the old internal DSL such as ``mul(...)``/``add(...)``.
    """
    templates = proposal.get("templates")
    if not isinstance(templates, list) or not templates:
        raise ValueError("LLM response must contain a non-empty templates array")
    if len(templates) > 5:
        raise ValueError("LLM response templates array must contain at most 5 entries")
    for template in templates:
        if not isinstance(template, str) or not template.strip():
            raise ValueError(f"template must be a non-empty string: {template!r}")
        if re.search(r"(?<![A-Za-z0-9_.])(add|mul)\s*\(", template):
            raise ValueError(f"template uses old DSL instead of Python arithmetic: {template}")
        try:
            ast.parse(template, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"template is not valid Python expression syntax: {template}") from exc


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


def _evaluate_llm_terms(candidate: dict[str, Any], problem: str, data_root: str) -> dict[str, Any]:
    meta = adapter.load_metadata(problem, data_root)
    params = adapter.pde_parameters(meta)
    grids = adapter.load_grids(problem, data_root)
    mask = adapter.interior_mask(grids.xs, exclude_boundaries=True)
    xs = grids.xs[mask]
    pred = np.zeros_like(xs, dtype=float)
    parsed_terms: list[dict[str, Any]] = []
    for term in candidate.get("terms", []):
        basis = str(term.get("basis", "")).lower().strip()
        coef = float(term.get("coef"))
        if basis == "sin":
            if "alpha" in term:
                alpha = float(term["alpha"])
                pred += coef * np.sin(alpha * xs)
            else:
                k = int(term.get("k"))
                pred += coef * np.sin(k * np.pi * xs)
        elif basis == "cos":
            if "alpha" in term:
                alpha = float(term["alpha"])
                pred += coef * np.cos(alpha * xs)
            else:
                k = int(term.get("k"))
                pred += coef * np.cos(k * np.pi * xs)
        elif basis == "poly":
            pred += coef * (xs ** int(term.get("degree", 0)))
        elif basis == "exp":
            pred += coef * np.exp(float(term.get("alpha", 1.0)) * xs)
        elif basis == "gaussian":
            center = float(term.get("center", 0.5))
            width = max(float(term.get("width", 0.1)), 1e-12)
            pred += coef * np.exp(-((xs - center) / width) ** 2)
        elif basis == "rational":
            scale = float(term.get("scale", 1.0))
            power = int(term.get("power", 1))
            pred += coef / (1.0 + np.abs(scale * xs) ** max(1, power))
        elif basis == "spline_hat":
            center = float(term.get("center", 0.5))
            width = max(float(term.get("width", 0.1)), 1e-12)
            pred += coef * np.maximum(1.0 - np.abs(xs - center) / width, 0.0)
        else:
            raise ValueError(f"unsupported basis: {basis}")
        parsed = {"basis": basis, "coef": coef}
        if basis in {"sin", "cos"}:
            if "alpha" in term:
                parsed["alpha"] = float(term["alpha"])
            else:
                parsed["k"] = k
        if basis == "poly":
            parsed["degree"] = int(term.get("degree", 0))
        for key in ("alpha", "center", "width", "scale", "power"):
            if key in term:
                parsed[key] = term[key]
        parsed_terms.append(parsed)

    u_t = grids.values["u_t"][:, mask]
    u = grids.values["u"][:, mask]
    u_xx = grids.values["u_xx"][:, mask]
    rhs = params["alpha"] * u_xx + params["beta"] * u + params["gamma"] * pred[None, :]
    residual = u_t - rhs
    mse = float(np.mean(residual**2))
    centered_denom = float(np.mean((u_t - np.mean(u_t)) ** 2))
    raw_denom = float(np.mean(u_t**2))
    active_harmonics = sorted({term["k"] for term in parsed_terms if "k" in term and abs(term["coef"]) > 1e-5})
    return {
        "terms": parsed_terms,
        "expression": candidate.get("expression"),
        "comparison": "direct_pde_ut",
        "pde_residual_mse": mse,
        "pde_ut_nmse_centered": mse / centered_denom if centered_denom else mse,
        "pde_ut_nmse_raw": mse / raw_denom if raw_denom else mse,
        "pde_residual_mean_abs": float(np.mean(np.abs(residual))),
        "pde_residual_max_abs": float(np.max(np.abs(residual))),
        "active_harmonics": active_harmonics,
        "grid_points_compared": int(u_t.size),
        "x_points_compared": int(len(xs)),
    }


def _observed_forcing_target(problem: str, data_root: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute the fitting target from existing PDE rows; not used as prompt text."""
    meta = adapter.load_metadata(problem, data_root)
    params = adapter.pde_parameters(meta)
    grids = adapter.load_grids(problem, data_root)
    mask = adapter.interior_mask(grids.xs, exclude_boundaries=True)
    xs = grids.xs[mask]
    y_by_time = (
        grids.values["u_t"][:, mask]
        - params["alpha"] * grids.values["u_xx"][:, mask]
        - params["beta"] * grids.values["u"][:, mask]
    ) / params["gamma"]
    return xs, np.mean(y_by_time, axis=0)


def _dictionary_specs(proposal: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(proposal.get("templates"), list):
        templates = [item for item in proposal["templates"] if isinstance(item, str)]
        return [{"templates": templates}] if templates else []
    if isinstance(proposal.get("candidate_dictionaries"), list):
        return [item for item in proposal["candidate_dictionaries"] if isinstance(item, dict)]
    if isinstance(proposal.get("dictionary"), dict):
        return [proposal["dictionary"]]
    if isinstance(proposal.get("dictionaries"), list):
        return [item for item in proposal["dictionaries"] if isinstance(item, dict)]
    if proposal.get("terms"):
        return [{"family": "legacy_terms", "terms": proposal["terms"]}]
    return []


def _dictionary_design(xs: np.ndarray, spec: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Deprecated hidden dictionary expansion path.

    LLM experiments must fit the returned Python expression templates directly.
    This function intentionally refuses family/basis dictionaries so sin/cos/exp/
    power terms are never auto-expanded behind the prompt.
    """
    raise RuntimeError("dictionary/family basis expansion is disabled; fit Python templates directly")

def _template_design(xs: np.ndarray, templates: list[str]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Deprecated guard against the old hidden dictionary-expansion path.

    LLM templates are no longer expanded into automatic sin/cos/exp/power
    dictionaries. They are fitted directly by _fit_python_templates.
    """
    raise RuntimeError("automatic template dictionary expansion is disabled; fit Python templates directly")


def _fit_sparse_coefficients(
    design: np.ndarray,
    target: np.ndarray,
    *,
    max_terms: int = 16,
    target_max_abs_tol: float = 1e-8,
) -> tuple[np.ndarray, list[int]]:
    """Greedy sparse least squares over the internally instantiated dictionary."""
    if design.ndim != 2 or design.shape[0] != len(target):
        raise ValueError("design/target shape mismatch")
    norms = np.linalg.norm(design, axis=0)
    valid = norms > 1e-14
    if not np.any(valid):
        raise ValueError("dictionary design has no non-zero columns")
    scaled = np.zeros_like(design, dtype=float)
    scaled[:, valid] = design[:, valid] / norms[valid]

    residual = np.asarray(target, dtype=float).copy()
    selected: list[int] = []
    best_coef = np.zeros(0, dtype=float)
    best_max_abs = float(np.max(np.abs(residual)))
    limit = min(max_terms, design.shape[1])
    for _ in range(limit):
        corr = np.abs(scaled.T @ residual)
        if selected:
            corr[selected] = -np.inf
        next_index = int(np.argmax(corr))
        if not np.isfinite(corr[next_index]) or corr[next_index] <= 1e-14:
            break
        trial_selected = selected + [next_index]
        trial_design = design[:, trial_selected]
        trial_coef, *_ = np.linalg.lstsq(trial_design, target, rcond=None)
        trial_residual = target - trial_design @ trial_coef
        trial_max_abs = float(np.max(np.abs(trial_residual)))
        selected = trial_selected
        best_coef = trial_coef
        residual = trial_residual
        best_max_abs = trial_max_abs
        if best_max_abs <= target_max_abs_tol:
            break

    if not selected:
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        return coef, list(range(design.shape[1]))
    return best_coef, selected


def _candidate_from_fit(terms: list[dict[str, Any]], coef: np.ndarray, threshold: float) -> dict[str, Any]:
    fitted_terms: list[dict[str, Any]] = []
    for term, value in zip(terms, coef):
        c = float(value)
        if abs(c) < threshold:
            continue
        if term["basis"] in {"sin", "cos"}:
            if "alpha" in term:
                fitted_terms.append({"basis": term["basis"], "alpha": float(term["alpha"]), "coef": c})
            else:
                fitted_terms.append({"basis": term["basis"], "k": int(term["k"]), "coef": c})
        elif term["basis"] == "poly":
            fitted_terms.append({"basis": "poly", "degree": int(term["degree"]), "coef": c})
        elif term["basis"] in {"exp", "gaussian", "rational", "spline_hat"}:
            copied = dict(term)
            copied["coef"] = c
            fitted_terms.append(copied)
    expression_parts = []
    for term in fitted_terms:
        if term["basis"] in {"sin", "cos"}:
            if "alpha" in term:
                expression_parts.append(f"{term['coef']:.12g}*np.{term['basis']}({term['alpha']}*x)")
            else:
                expression_parts.append(f"{term['coef']:.12g}*np.{term['basis']}({term['k']}*np.pi*x)")
        elif term["basis"] == "poly":
            expression_parts.append(f"{term['coef']:.12g}*np.power(x, {term['degree']})")
        elif term["basis"] == "exp":
            expression_parts.append(f"{term['coef']:.12g}*np.exp({term['alpha']}*x)")
        elif term["basis"] == "gaussian":
            expression_parts.append(f"{term['coef']:.12g}*np.exp(-np.power((x-{term['center']})/{term['width']}, 2))")
        elif term["basis"] == "rational":
            expression_parts.append(f"{term['coef']:.12g}/(1+np.power(np.abs({term['scale']}*x), {term['power']}))")
        elif term["basis"] == "spline_hat":
            expression_parts.append(f"{term['coef']:.12g}*np.maximum(1-np.abs(x-{term['center']})/{term['width']}, 0)")
    expression = " + ".join(expression_parts)
    return {"terms": fitted_terms, "expression": expression or "0"}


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
                        "active_harmonics_pass": True,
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
        "reference_harmonics_evaluation_only": [],
        "fit_threshold": threshold,
        "fit_mode": "direct_python_expression_no_basis_expansion",
        "results": results,
        "best": best,
    }


def _reference_harmonics(problem: str, data_root: str) -> list[int]:
    meta = adapter.load_metadata(problem, data_root)
    coeffs = meta.get("forcing_coefficients") or {}
    return sorted(int(str(key).lstrip("k")) for key in coeffs)


def _fit_llm_dictionaries(
    proposal: dict[str, Any],
    problem: str,
    data_root: str,
    threshold: float = 1e-8,
    *,
    use_reference_harmonics: bool = True,
) -> dict[str, Any]:
    specs = _dictionary_specs(proposal)
    if not specs:
        raise ValueError("LLM response did not contain templates")
    if isinstance(proposal.get("templates"), list):
        templates = [item for item in proposal["templates"] if isinstance(item, str)]
        return _fit_python_templates(templates, problem, data_root, threshold)

    xs, target = _observed_forcing_target(problem, data_root)
    reference_harmonics = _reference_harmonics(problem, data_root) if use_reference_harmonics else []
    results: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        try:
            design, basis_terms = _dictionary_design(xs, spec)
            has_reference_harmonics = bool(reference_harmonics)
            design_variants: list[tuple[str, np.ndarray, list[dict[str, Any]]]] = [("full", design, basis_terms)]
            if not has_reference_harmonics:
                trig_pi_indices = [
                    i
                    for i, term in enumerate(basis_terms)
                    if term.get("basis") in {"sin", "cos"} and "k" in term
                ]
                if trig_pi_indices and len(trig_pi_indices) != len(basis_terms):
                    design_variants.append(
                        (
                            "trig_pi_only",
                            design[:, trig_pi_indices],
                            [basis_terms[i] for i in trig_pi_indices],
                        )
                    )

            variant_results = []
            for variant_name, variant_design, variant_terms in design_variants:
                if has_reference_harmonics:
                    coef, *_ = np.linalg.lstsq(variant_design, target, rcond=None)
                    selected_terms = variant_terms
                else:
                    coef, selected_indices = _fit_sparse_coefficients(variant_design, target)
                    selected_terms = [variant_terms[i] for i in selected_indices]
                fitted_variant = _candidate_from_fit(selected_terms, coef, threshold)
                evaluation_variant = _evaluate_llm_terms(fitted_variant, problem, data_root)
                variant_results.append((variant_name, fitted_variant, evaluation_variant))

            variant_name, fitted, evaluation = min(
                variant_results,
                key=lambda item: (
                    item[2]["pde_residual_max_abs"] >= 1e-8,
                    item[2]["pde_residual_mse"],
                    len(item[1].get("terms", [])),
                ),
            )
            dictionary_harmonics = sorted(
                {int(term["k"]) for term in basis_terms if term.get("basis") in {"sin", "cos"} and "k" in term}
            )
            coverage_pass = (
                set(reference_harmonics).issubset(dictionary_harmonics)
                if has_reference_harmonics
                else True
            )
            active_pass = evaluation["active_harmonics"] == reference_harmonics if has_reference_harmonics else True
            residual_pass = evaluation["pde_residual_max_abs"] < 1e-8
            results.append(
                {
                    "index": index,
                    "dictionary": spec,
                    "dictionary_variant": variant_name,
                    "status": "fit",
                    "dictionary_harmonics": dictionary_harmonics,
                    "covers_reference_harmonics": coverage_pass,
                    "fitted_candidate": fitted,
                    "evaluation": evaluation,
                    "acceptance": {
                        "coverage_pass": coverage_pass,
                        "residual_pass": residual_pass,
                        "active_harmonics_pass": active_pass,
                        "pass": coverage_pass and residual_pass and active_pass,
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001 - report per-dictionary fit failures
            results.append({"index": index, "dictionary": spec, "status": "error", "error": str(exc)})

    fitted_results = [item for item in results if item.get("status") == "fit"]
    if not fitted_results:
        raise ValueError(f"no proposed dictionaries could be fit: {results}")
    best = min(fitted_results, key=lambda item: item["evaluation"]["pde_residual_mse"])
    return {
        "reference_harmonics_evaluation_only": reference_harmonics,
        "fit_threshold": threshold,
        "results": results,
        "best": best,
    }


def command_llm(args: argparse.Namespace) -> dict[str, Any]:
    prompt = _llm_prompt(args)
    _assert_llm_prompt_safe(prompt)
    proposal, raw_response = _call_openrouter(args, prompt)
    _assert_python_template_contract(proposal)
    fitted = _fit_llm_dictionaries(proposal, args.problem, args.data_root)
    out = {
        "problem": args.problem,
        "model": args.model,
        "llm_points": args.llm_points,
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
    return {
        "iteration": iteration,
        "templates": proposal.get("templates", []),
        "fitted_expression": candidate.get("expression"),
        "fitted_terms": len(candidate.get("terms", [])),
        "direct_pde_residual_max_abs": evaluation["pde_residual_max_abs"],
        "direct_pde_residual_mean_abs": evaluation["pde_residual_mean_abs"],
        "pde_ut_nmse_raw": evaluation["pde_ut_nmse_raw"],
        "acceptance": best["acceptance"],
    }


def command_evolve(args: argparse.Namespace) -> dict[str, Any]:
    max_iterations = max(1, int(args.max_iterations))
    history: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    use_reference_harmonics = not bool(args.strict_no_reference_harmonics)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for iteration in range(1, max_iterations + 1):
        prompt = _llm_prompt(args, history)
        _assert_llm_prompt_safe(prompt)
        (REPORT_DIR / f"{args.problem}_evolve_iter{iteration:02d}_prompt.txt").write_text(prompt, encoding="utf-8")
        proposal, raw_response = _call_openrouter(args, prompt)
        _assert_python_template_contract(proposal)
        write_json(REPORT_DIR / f"{args.problem}_evolve_iter{iteration:02d}_raw_response.json", json.loads(raw_response))
        try:
            fitted = _fit_llm_dictionaries(
                proposal,
                args.problem,
                args.data_root,
                use_reference_harmonics=use_reference_harmonics,
            )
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
                "templates": proposal.get("templates", []),
                "status": "fit_error",
                "error": str(exc),
                "direct_pde_residual_max_abs": None,
                "acceptance": {"pass": False},
            }
            attempts.append(
                {
                    "iteration": iteration,
                    "llm_proposal": proposal,
                    "status": "fit_error",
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
        "strict_no_reference_harmonics": bool(args.strict_no_reference_harmonics),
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
    parser.add_argument("--llm-points", type=int, default=33)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument(
        "--strict-no-reference-harmonics",
        action="store_true",
        help="Do not use metadata forcing_coefficients/reference harmonics inside LLM dictionary acceptance.",
    )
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
