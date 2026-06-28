#!/usr/bin/env python3
"""Runner for 06_large_pde direct-residual experiments."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.optimize import least_squares

import large_pde_adapter as adapter

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "outputs" / "reports"
RUN_VERSION = "pde_parameter_v1_20260625"
TargetKind = Literal["fx", "fxt", "gt"]
BENCHMARK_PDE_RESIDUAL_MAX_ABS_THRESHOLD = 1e-8
BENCHMARK_PASS_CRITERIA = {
    "source": "main:experiments/06_large_pde/run.py",
    "criteria": {
        "coverage_pass": "true for template-only f(x)/f(x,t) responses; legacy dictionary harmonics coverage is not used",
        "residual_pass": f"pde_residual_max_abs < {BENCHMARK_PDE_RESIDUAL_MAX_ABS_THRESHOLD:g}",
        "active_harmonics_pass": "true for template-only f(x)/f(x,t) responses; legacy active harmonics gate is not used",
        "pass": "coverage_pass and residual_pass and active_harmonics_pass",
    },
    "notes": (
        "This preserves the main-branch large_pde benchmark acceptance shape while keeping the "
        "current no-leakage template-only prompt contract."
    ),
}
ALLOWED_PRIMITIVES = ["add", "sub", "mul", "neg", "pow", "sin", "cos", "exp"]
FORBIDDEN_PROMPT_FRAGMENTS = (
    "known_pde",
    "available_data_not_in_prompt",
    "output_schema",
    "candidate_dictionaries",
    "family",
    "parameter_grid",
    "u.csv",
    "u_t.csv",
    "u_x.csv",
    "u_xx.csv",
    "ID_01.json",
    "np.pi",
    "fourier",
    "harmonic",
    "previous-best",
    "best_known",
    "target_mean",
    "f_data",
    "f_by_time",
    "f_hat",
)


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


def command_invalidate(args: argparse.Namespace) -> dict[str, Any]:
    payload = {
        "run_version": RUN_VERSION,
        "status": "invalidated",
        "invalidated_scope": "all pre-direct-residual LLM outputs under experiments/06_large_pde/outputs",
        "reason": (
            "Earlier LLM fitting could optimize an implied forcing proxy instead of the direct PDE residual. "
            "Those outputs are retained only as invalidated history and must not support conclusions."
        ),
        "valid_objective": {
            "fx": "u_t - (c_u_xx*u_xx + c_u*u + c_source*f_template(x))",
            "fxt": "u_t - (c_u_xx*u_xx + c_u*u + c_source*f_template(t,x))",
            "gt": [
                "u_t - (alpha*u_xx + beta*u)",
                "u(0,t) + u_x(0,t) - g_template(t)",
            ],
        },
        "forbidden_fit_rank_pass_paths": [
            "target",
            "target_mean",
            "f_data",
            "f_by_time",
            "f_hat",
            "metadata_truth",
            "abs(f-f_data)",
            "abs(f-f_truth)",
            "truth-derived formula-distance/proxy objectives",
        ],
    }
    write_json(REPORT_DIR / "INVALIDATED_PRE_DIRECT_RESIDUAL_LLM_RESULTS.json", payload)
    (REPORT_DIR / "INVALIDATED_PRE_DIRECT_RESIDUAL_LLM_RESULTS.md").write_text(
        "# Invalidated pre-direct-residual LLM results\n\n"
        "All earlier LLM result files in this output tree are invalid scientific evidence. "
        "The valid objective is now direct PDE residual fitting/ranking/pass-fail only.\n",
        encoding="utf-8",
    )
    return payload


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


def _prompt_payload(target_kind: TargetKind, iteration_history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    symbols: dict[str, str] = {
        "params[i]": "numeric parameter placeholder; values are determined only by the external optimizer",
        "np": "NumPy namespace for allowed primitives",
    }
    if target_kind in {"fx", "fxt"}:
        symbols["x"] = "spatial coordinate"
    if target_kind in {"fxt", "gt"}:
        symbols["t"] = "time coordinate"
    if target_kind == "gt":
        unknown = "g(t)"
        task = "Propose expression templates for the unknown left-boundary forcing g(t)."
        role = (
            "A separate evaluator will insert each template into the known left Robin boundary role "
            "u(0,t) + u_x(0,t) = g(t), optimize template params and the unknown PDE coefficients "
            "multiplying u_xx and u by direct residual, then separately report interior PDE residual "
            "and left boundary residual."
        )
    else:
        unknown = "f(x,t)" if target_kind == "fxt" else "f(x)"
        task = f"Propose expression templates for the unknown PDE source term {unknown}."
        role = (
            "A separate evaluator will insert each template into the PDE right-hand side and optimize both "
            "template params and the unknown PDE coefficients multiplying u_xx, u, and the source template by direct residual."
        )
    payload: dict[str, Any] = {
        "task": task,
        "pde_role": role,
        "symbols": symbols,
        "allowed_primitives": ALLOWED_PRIMITIVES,
        "template_rules": [
            "Return one JSON object only.",
            "The JSON object must contain exactly one key: templates.",
            "templates must be an array of 1 to 5 Python expression strings.",
            "Use numeric params indices only when a shape parameter is needed, for example params[0], params[1].",
            "Do not assign values to params.",
            "Do not include fixed numeric constants, fixed exponents, named mathematical constants, or ranges.",
            "Use np.sin(...), np.cos(...), np.exp(...), and np.power(base, exponent) for nonlinear primitives.",
            "Never use the ** operator; use np.power(base, params[i]) instead.",
            "Use normal Python arithmetic operators, not add(...) or mul(...).",
            "Do not include prose outside JSON.",
        ],
        "response_shape": {"templates": ["<expression template string>"]},
    }
    if target_kind == "gt":
        payload["gt_structure_guidance"] = [
            "Templates must use t explicitly.",
            "Templates represent the left-boundary forcing only, not an interior source term.",
            "Keep the template as a shape expression; the external optimizer will determine params values.",
        ]
    if target_kind == "fxt":
        payload["fxt_structure_guidance"] = [
            "Templates should combine x and t in the expression.",
            "Separable products and compositions of x-dependent and t-dependent factors are allowed.",
            "Prefer shape-only source templates; a separate PDE source coefficient will scale the template.",
            "Use np.power(t, params[i]) or np.power(x, params[i]) for variable powers; put any coefficient in a separate params[j].",
        ]
    if iteration_history:
        payload["previous_attempt_feedback"] = [_sanitize_feedback_for_prompt(item) for item in iteration_history[-5:]]
        payload["iteration_guidance"] = [
            "Use feedback only as residual/error feedback, not as a source of ground truth.",
            "If direct residual is high, propose structurally different templates.",
            "Do not repeat templates that already failed unless feedback shows near-pass behavior.",
        ]
    return payload


def _llm_prompt(args: argparse.Namespace, iteration_history: list[dict[str, Any]] | None = None) -> str:
    return _llm_prompt_for_kind("fx", iteration_history)


def _llm_prompt_fxt(args: argparse.Namespace, iteration_history: list[dict[str, Any]] | None = None) -> str:
    return _llm_prompt_for_kind("fxt", iteration_history)


def _llm_prompt_gt(args: argparse.Namespace, iteration_history: list[dict[str, Any]] | None = None) -> str:
    return _llm_prompt_for_kind("gt", iteration_history)


def _sanitize_feedback_for_prompt(feedback: dict[str, Any]) -> dict[str, Any]:
    """Keep evolve feedback numeric/status-only so prompts never echo formulas."""
    allowed = {
        "iteration",
        "status",
        "target_kind",
        "direct_pde_residual_max_abs",
        "direct_pde_residual_mean_abs",
        "pde_ut_nmse_raw",
        "left_boundary_residual_max_abs",
        "left_boundary_residual_mean_abs",
        "left_boundary_nmse_raw",
        "combined_residual_mse",
        "pass",
        "residual_pass",
        "pde_residual_pass",
        "left_boundary_residual_pass",
        "valid_fit_attempts",
        "error_type",
    }
    return {key: feedback[key] for key in allowed if key in feedback}


def _llm_prompt_for_kind(target_kind: TargetKind, iteration_history: list[dict[str, Any]] | None = None) -> str:
    prompt = (
        "You design symbolic expression templates for a PDE source term. "
        "Return strict JSON only, no markdown.\n"
        + json.dumps(_prompt_payload(target_kind, iteration_history), indent=2, sort_keys=True)
    )
    _assert_llm_prompt_safe(prompt)
    return prompt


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


def _assert_python_template_contract(proposal: dict[str, Any], *, target_kind: TargetKind = "fx") -> None:
    """Reject anything except the template-only contract."""
    templates = proposal.get("templates")
    if set(proposal) != {"templates"}:
        raise ValueError("LLM response must contain only one key: templates")
    if not isinstance(templates, list) or not templates:
        raise ValueError("LLM response must contain a non-empty templates array")
    if len(templates) > 5:
        raise ValueError("LLM response templates array must contain at most 5 entries")
    allowed_names = {"params", "np"}
    if target_kind in {"fx", "fxt"}:
        allowed_names.add("x")
    if target_kind in {"fxt", "gt"}:
        allowed_names.add("t")
    allowed_np_calls = {"sin", "cos", "exp", "power"}
    for template in templates:
        if not isinstance(template, str) or not template.strip():
            raise ValueError(f"template must be a non-empty string: {template!r}")
        lowered = template.lower()
        if re.search(r"(?<![A-Za-z0-9_.])(add|mul)\s*\(", template):
            raise ValueError(f"template uses old DSL instead of Python arithmetic: {template}")
        if "**" in template:
            raise ValueError(f"template must use np.power(base, params[i]) instead of **: {template}")
        if "pi" in lowered or "fourier" in lowered or "frequency" in lowered or "harmonic" in lowered:
            raise ValueError(f"template must not contain pi/frequency hints: {template}")
        try:
            tree = ast.parse(template, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"template is not valid Python expression syntax: {template}") from exc

        if target_kind in {"fxt", "gt"} and not any(isinstance(node, ast.Name) and node.id == "t" for node in ast.walk(tree)):
            target_name = "g(t)" if target_kind == "gt" else "f(x,t)"
            raise ValueError(f"{target_name} templates must use t explicitly: {template}")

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
                if node.id not in allowed_names:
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


def _eval_python_template(
    template: str,
    x: np.ndarray,
    params: np.ndarray,
    *,
    t: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate one LLM-proposed Python expression in a restricted namespace."""
    locals_payload: dict[str, Any] = {"x": x, "params": params}
    if t is not None:
        locals_payload["t"] = t
    with np.errstate(all="ignore"):
        value = eval(  # noqa: S307 - restricted expression evaluator for experiment templates
            template,
            {"__builtins__": {}, "np": np},
            locals_payload,
        )
    arr = np.asarray(value, dtype=float)
    expected_shape = x.shape
    if arr.shape == ():
        arr = np.full(expected_shape, float(arr), dtype=float)
    try:
        arr = np.broadcast_to(arr, expected_shape).astype(float, copy=False)
    except ValueError as exc:
        raise ValueError(f"template returned shape {arr.shape}, expected/broadcastable to {expected_shape}: {template}") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"template produced non-finite values: {template}")
    return arr


def _format_template_with_params(template: str, params: np.ndarray) -> str:
    expr = template
    for index, value in enumerate(params):
        expr = re.sub(rf"params\[{index}\]", f"{float(value):.12g}", expr)
    return expr


def _assert_llm_prompt_safe(prompt: str) -> None:
    """Check prompt for secrets and approved non-leakage constraints."""
    forbidden_secret_markers = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "Bearer ", "KEY=")
    leaked = [marker for marker in forbidden_secret_markers if marker in prompt]
    lowered = prompt.lower()
    leaked.extend(marker for marker in FORBIDDEN_PROMPT_FRAGMENTS if marker.lower() in lowered)
    if leaked:
        raise ValueError(f"prompt text leaks forbidden marker(s): {sorted(set(leaked))}")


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


def _residual_arrays(problem: str, data_root: str, *, target_kind: TargetKind, fit_subset: bool) -> dict[str, Any]:
    grids = adapter.load_grids(problem, data_root)
    mask = adapter.interior_mask(grids.xs, exclude_boundaries=True)
    x_idx = np.flatnonzero(mask)
    t_idx = np.arange(len(grids.times))
    if fit_subset:
        x_idx = x_idx[adapter._even_indices(len(x_idx), min(len(x_idx), 81))]
        t_idx = adapter._even_indices(len(t_idx), min(len(t_idx), 41))
    xs = grids.xs[x_idx]
    ts = grids.times[t_idx]
    if target_kind == "fx":
        eval_x = xs
        eval_t = None
        u_t = grids.values["u_t"][np.ix_(t_idx, x_idx)]
        u = grids.values["u"][np.ix_(t_idx, x_idx)]
        u_xx = grids.values["u_xx"][np.ix_(t_idx, x_idx)]
    else:
        tt, xx = np.meshgrid(ts, xs, indexing="ij")
        eval_x = xx
        eval_t = tt
        u_t = grids.values["u_t"][np.ix_(t_idx, x_idx)]
        u = grids.values["u"][np.ix_(t_idx, x_idx)]
        u_xx = grids.values["u_xx"][np.ix_(t_idx, x_idx)]
    return {
        "x": eval_x,
        "t": eval_t,
        "u_t": u_t,
        "u": u,
        "u_xx": u_xx,
        "n_times": int(len(t_idx)),
        "n_x": int(len(x_idx)),
    }


def _broadcast_source_prediction(pred: np.ndarray, arrays: dict[str, Any]) -> np.ndarray:
    pred_arr = np.asarray(pred, dtype=float)
    if pred_arr.ndim == 1:
        pred_arr = pred_arr[None, :]
    try:
        pred_arr = np.broadcast_to(pred_arr, arrays["u_t"].shape).astype(float, copy=False)
    except ValueError as exc:
        raise ValueError(f"source prediction shape {pred_arr.shape} is not broadcastable to {arrays['u_t'].shape}") from exc
    return pred_arr


def _solve_pde_coefficients(pred: np.ndarray, arrays: dict[str, Any]) -> dict[str, Any]:
    """Fit PDE coefficients from measured derivatives and one source template.

    The learned equation is:

        u_t = c_u_xx*u_xx + c_u*u + c_source*f_template

    This intentionally does not read metadata PDE coefficients.  If the source
    template contains an arbitrary amplitude, ``c_source`` is an effective
    coefficient for that normalized/fitted template rather than an independently
    identifiable metadata gamma.
    """
    pred_arr = _broadcast_source_prediction(pred, arrays)
    design = np.column_stack(
        [
            arrays["u_xx"].ravel(),
            arrays["u"].ravel(),
            pred_arr.ravel(),
        ]
    )
    target = arrays["u_t"].ravel()
    coeffs, residual_sums, rank, singular_values = np.linalg.lstsq(design, target, rcond=None)
    fitted = design @ coeffs
    residual = target - fitted
    return {
        "coefficients": {
            "u_xx": float(coeffs[0]),
            "u": float(coeffs[1]),
            "source": float(coeffs[2]),
        },
        "rank": int(rank),
        "singular_values": [float(v) for v in singular_values],
        "residual_sums": [float(v) for v in residual_sums],
        "residual": residual.reshape(arrays["u_t"].shape),
    }


def _direct_pde_residual(
    pred: np.ndarray,
    arrays: dict[str, Any],
    pde_coefficients: dict[str, float],
) -> np.ndarray:
    pred_arr = _broadcast_source_prediction(pred, arrays)
    rhs = (
        float(pde_coefficients["u_xx"]) * arrays["u_xx"]
        + float(pde_coefficients["u"]) * arrays["u"]
        + float(pde_coefficients["source"]) * pred_arr
    )
    u_t = arrays["u_t"]
    residual = u_t - rhs
    if not np.all(np.isfinite(residual)):
        raise ValueError("non-finite direct PDE residual")
    return residual


def _gt_residual_arrays(problem: str, data_root: str, *, fit_subset: bool) -> dict[str, Any]:
    """Return interior PDE arrays plus left/right Robin boundary traces for g(t).

    This path intentionally treats the boundary form as known experiment
    structure and does not read metadata truth for fitting.
    """
    grids = adapter.load_grids(problem, data_root)
    mask = adapter.interior_mask(grids.xs, exclude_boundaries=True)
    x_idx = np.flatnonzero(mask)
    t_idx = np.arange(len(grids.times))
    if fit_subset:
        x_idx = x_idx[adapter._even_indices(len(x_idx), min(len(x_idx), 81))]
        t_idx = adapter._even_indices(len(t_idx), min(len(t_idx), 101))
    return {
        "t": grids.times[t_idx],
        "u_t": grids.values["u_t"][np.ix_(t_idx, x_idx)],
        "u": grids.values["u"][np.ix_(t_idx, x_idx)],
        "u_xx": grids.values["u_xx"][np.ix_(t_idx, x_idx)],
        "left_trace": grids.values["u"][t_idx, 0] + grids.values["u_x"][t_idx, 0],
        "right_trace": grids.values["u"][t_idx, -1] + grids.values["u_x"][t_idx, -1],
        "n_times": int(len(t_idx)),
        "n_x": int(len(x_idx)),
    }


def _eval_gt_template(template: str, t: np.ndarray, params: np.ndarray) -> np.ndarray:
    t_arr = np.asarray(t, dtype=float)
    zeros = np.zeros_like(t_arr, dtype=float)
    return _eval_python_template(template, zeros, params, t=t_arr)


def _solve_gt_pde_coefficients(arrays: dict[str, Any]) -> dict[str, Any]:
    """Fit alpha/beta from interior direct PDE residual."""
    design = np.column_stack([arrays["u_xx"].ravel(), arrays["u"].ravel()])
    target = arrays["u_t"].ravel()
    coeffs, residual_sums, rank, singular_values = np.linalg.lstsq(design, target, rcond=None)
    fitted = design @ coeffs
    residual = target - fitted
    return {
        "coefficients": {"alpha": float(coeffs[0]), "beta": float(coeffs[1])},
        "rank": int(rank),
        "singular_values": [float(v) for v in singular_values],
        "residual_sums": [float(v) for v in residual_sums],
        "residual": residual.reshape(arrays["u_t"].shape),
    }


def _evaluate_gt_candidate(
    candidate: dict[str, Any],
    problem: str,
    data_root: str,
    *,
    pde_threshold: float,
    boundary_threshold: float,
) -> dict[str, Any]:
    arrays = _gt_residual_arrays(problem, data_root, fit_subset=False)
    expr = str(candidate.get("expression") or "")
    if not expr:
        raise ValueError("g(t) expression candidate is empty")
    pred = _eval_gt_template(expr, arrays["t"], np.zeros(0, dtype=float))
    pde_fit = candidate.get("pde_fit")
    if isinstance(pde_fit, dict) and isinstance(pde_fit.get("coefficients"), dict):
        pde_coefficients = pde_fit["coefficients"]
        pde_residual = arrays["u_t"] - (
            float(pde_coefficients["alpha"]) * arrays["u_xx"]
            + float(pde_coefficients["beta"]) * arrays["u"]
        )
    else:
        pde_fit = _solve_gt_pde_coefficients(arrays)
        pde_coefficients = pde_fit["coefficients"]
        pde_residual = pde_fit["residual"]
    left_residual = arrays["left_trace"] - pred
    right_residual = arrays["right_trace"]
    if not (np.all(np.isfinite(pde_residual)) and np.all(np.isfinite(left_residual))):
        raise ValueError("non-finite g(t) residual")
    pde_mse = float(np.mean(pde_residual**2))
    left_mse = float(np.mean(left_residual**2))
    pde_raw = float(np.mean(arrays["u_t"] ** 2))
    left_raw = float(np.mean(arrays["left_trace"] ** 2))
    pde_max = float(np.max(np.abs(pde_residual)))
    left_max = float(np.max(np.abs(left_residual)))
    pde_pass = pde_max < pde_threshold
    left_pass = left_max < boundary_threshold
    return {
        "terms": [],
        "expression": expr,
        "target_kind": "gt",
        "comparison": "direct_pde_and_left_robin_boundary_residual_with_unknown_pde_coefficients",
        "pde_coefficients": {
            "alpha": float(pde_coefficients["alpha"]),
            "beta": float(pde_coefficients["beta"]),
        },
        "pde_residual_mse": pde_mse,
        "pde_ut_nmse_raw": pde_mse / pde_raw if pde_raw else pde_mse,
        "pde_residual_mean_abs": float(np.mean(np.abs(pde_residual))),
        "pde_residual_max_abs": pde_max,
        "left_boundary_residual_mse": left_mse,
        "left_boundary_nmse_raw": left_mse / left_raw if left_raw else left_mse,
        "left_boundary_residual_mean_abs": float(np.mean(np.abs(left_residual))),
        "left_boundary_residual_max_abs": left_max,
        "right_boundary_residual_mean_abs_report_only": float(np.mean(np.abs(right_residual))),
        "right_boundary_residual_max_abs_report_only": float(np.max(np.abs(right_residual))),
        "combined_residual_mse": pde_mse + left_mse,
        "grid_points_compared": int(arrays["u_t"].size),
        "x_points_compared": int(arrays["n_x"]),
        "time_points_compared": int(arrays["n_times"]),
        "pde_residual_pass": pde_pass,
        "left_boundary_residual_pass": left_pass,
        "pass": bool(pde_pass and left_pass),
    }


def _fit_one_gt_template(
    template: str,
    problem: str,
    data_root: str,
    *,
    pde_threshold: float = 1e-8,
    boundary_threshold: float = 2e-2,
) -> dict[str, Any]:
    _assert_python_template_contract({"templates": [template]}, target_kind="gt")
    n_params = _template_param_count(template)
    if n_params > 8:
        raise ValueError(f"template uses too many parameters ({n_params}); max is 8: {template}")

    arrays = _gt_residual_arrays(problem, data_root, fit_subset=True)
    pde_fit = _solve_gt_pde_coefficients(arrays)
    pde_values = pde_fit["residual"].ravel()

    def residual(theta: np.ndarray) -> np.ndarray:
        try:
            pred = _eval_gt_template(template, arrays["t"], theta)
            boundary_values = arrays["left_trace"] - pred
            values = np.concatenate([pde_values, boundary_values])
        except Exception:  # noqa: BLE001 - optimizer explores invalid parameter regions
            values = np.full(arrays["u_t"].size + arrays["left_trace"].size, 1e12, dtype=float)
        if not np.all(np.isfinite(values)):
            return np.full(arrays["u_t"].size + arrays["left_trace"].size, 1e12, dtype=float)
        return values

    starts = [np.zeros(n_params)]
    if n_params:
        starts.extend([np.ones(n_params), -np.ones(n_params)])
        starts.extend([np.full(n_params, 2.0), np.full(n_params, -2.0)])
        rng = np.random.default_rng(20260625)
        for _ in range(5):
            starts.append(rng.normal(0.0, 1.5, size=n_params))

    best_result = None
    best_cost = float("inf")
    errors: list[str] = []
    for start in starts:
        try:
            result = least_squares(
                residual,
                start,
                max_nfev=500,
                xtol=1e-11,
                ftol=1e-11,
                gtol=1e-11,
            )
            values = residual(result.x)
            cost = float(np.mean(values**2))
            if np.isfinite(cost) and cost < best_cost:
                best_cost = cost
                best_result = result
        except Exception as exc:  # noqa: BLE001 - keep per-template diagnostics
            errors.append(str(exc))

    if best_result is None:
        raise ValueError(f"g(t) template optimization failed: {errors[:3]}")
    expression = _format_template_with_params(template, best_result.x)
    candidate = {
        "template": template,
        "params": [float(v) for v in best_result.x],
        "expression": expression,
        "terms": [],
        "target_kind": "gt",
        "pde_fit": {
            "coefficient_model": "u_t = alpha*u_xx + beta*u",
            "coefficients": pde_fit["coefficients"],
            "rank": pde_fit["rank"],
            "singular_values": pde_fit["singular_values"],
        },
        "optimizer": {
            "objective": "joint_direct_pde_and_left_robin_boundary_residual",
            "method": "scipy.optimize.least_squares",
            "n_params": n_params,
            "n_pde_coefficients": 2,
            "fit_subset_points": int(arrays["u_t"].size + arrays["left_trace"].size),
            "boundary_threshold": boundary_threshold,
            "pde_threshold": pde_threshold,
            "cost": best_cost,
            "nfev": int(best_result.nfev),
            "success": bool(best_result.success),
            "message": str(best_result.message),
        },
    }
    evaluation = _evaluate_gt_candidate(
        candidate,
        problem,
        data_root,
        pde_threshold=pde_threshold,
        boundary_threshold=boundary_threshold,
    )
    return {"candidate": candidate, "evaluation": evaluation}


def _fit_gt_templates(
    templates: list[str],
    problem: str,
    data_root: str,
    *,
    pde_threshold: float = 1e-8,
    boundary_threshold: float = 2e-2,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for index, template in enumerate(templates):
        try:
            fitted = _fit_one_gt_template(
                template,
                problem,
                data_root,
                pde_threshold=pde_threshold,
                boundary_threshold=boundary_threshold,
            )
            evaluation = fitted["evaluation"]
            results.append(
                {
                    "index": index,
                    "dictionary": {"template": template},
                    "status": "fit",
                    "dictionary_variant": "gt_direct_python_expression",
                    "fitted_candidate": fitted["candidate"],
                    "evaluation": evaluation,
                    "acceptance": {
                        "pde_residual_pass": evaluation["pde_residual_pass"],
                        "left_boundary_residual_pass": evaluation["left_boundary_residual_pass"],
                        "pass": evaluation["pass"],
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001 - report all candidate failures
            results.append({"index": index, "dictionary": {"template": template}, "status": "error", "error": str(exc)})
    fitted_results = [item for item in results if item.get("status") == "fit"]
    if not fitted_results:
        raise ValueError(f"no proposed g(t) Python templates could be fit: {results}")
    best = min(fitted_results, key=lambda item: item["evaluation"]["combined_residual_mse"])
    return {
        "fit_thresholds": {"pde_residual_max_abs": pde_threshold, "left_boundary_residual_max_abs": boundary_threshold},
        "fit_mode": "gt_direct_pde_and_left_robin_boundary_residual_unknown_pde_coefficients",
        "objective": "joint_direct_pde_and_left_robin_boundary_residual",
        "results": results,
        "best": best,
    }


def _evaluate_expression_candidate(
    candidate: dict[str, Any],
    problem: str,
    data_root: str,
    *,
    target_kind: TargetKind = "fx",
) -> dict[str, Any]:
    arrays = _residual_arrays(problem, data_root, target_kind=target_kind, fit_subset=False)
    expr = str(candidate.get("expression") or "")
    if not expr:
        raise ValueError("expression candidate is empty")
    pred = _eval_python_template(expr, arrays["x"], np.zeros(0, dtype=float), t=arrays["t"])
    pde_fit = candidate.get("pde_fit")
    pde_coefficients = None
    if isinstance(pde_fit, dict) and isinstance(pde_fit.get("coefficients"), dict):
        pde_coefficients = pde_fit["coefficients"]
    elif isinstance(candidate.get("pde_coefficients"), dict):
        pde_coefficients = candidate["pde_coefficients"]
    else:
        pde_coefficients = _solve_pde_coefficients(pred, arrays)["coefficients"]
    residual = _direct_pde_residual(pred, arrays, pde_coefficients)
    u_t = arrays["u_t"]
    mse = float(np.mean(residual**2))
    centered_denom = float(np.mean((u_t - np.mean(u_t)) ** 2))
    raw_denom = float(np.mean(u_t**2))
    return {
        "terms": [],
        "expression": expr,
        "target_kind": target_kind,
        "comparison": "direct_pde_residual_with_unknown_pde_coefficients",
        "pde_coefficients": {
            "u_xx": float(pde_coefficients["u_xx"]),
            "u": float(pde_coefficients["u"]),
            "source": float(pde_coefficients["source"]),
        },
        "pde_residual_mse": mse,
        "pde_ut_nmse_centered": mse / centered_denom if centered_denom else mse,
        "pde_ut_nmse_raw": mse / raw_denom if raw_denom else mse,
        "pde_residual_mean_abs": float(np.mean(np.abs(residual))),
        "pde_residual_max_abs": float(np.max(np.abs(residual))),
        "grid_points_compared": int(u_t.size),
        "x_points_compared": int(arrays["n_x"]),
        "time_points_compared": int(arrays["n_times"]),
    }


def _fit_one_python_template(
    template: str,
    problem: str,
    data_root: str,
    *,
    target_kind: TargetKind = "fx",
) -> dict[str, Any]:
    _assert_python_template_contract({"templates": [template]}, target_kind=target_kind)
    n_params = _template_param_count(template)
    if n_params > 8:
        raise ValueError(f"template uses too many parameters ({n_params}); max is 8: {template}")

    arrays = _residual_arrays(problem, data_root, target_kind=target_kind, fit_subset=True)

    def residual(theta: np.ndarray) -> np.ndarray:
        try:
            pred = _eval_python_template(template, arrays["x"], theta, t=arrays["t"])
            pde_fit = _solve_pde_coefficients(pred, arrays)
            values = pde_fit["residual"].ravel()
        except Exception:  # noqa: BLE001 - optimizer explores invalid parameter regions
            values = np.full(arrays["u_t"].size, 1e12, dtype=float)
        if not np.all(np.isfinite(values)):
            return np.full(arrays["u_t"].size, 1e12, dtype=float)
        return values

    starts = [np.zeros(n_params)]
    if n_params:
        starts.extend([np.ones(n_params), -np.ones(n_params)])
        rng = np.random.default_rng(20260624)
        for _ in range(3):
            starts.append(rng.normal(0.0, 1.5, size=n_params))

    best_result = None
    best_cost = float("inf")
    errors: list[str] = []
    for start in starts:
        try:
            result = least_squares(
                residual,
                start,
                max_nfev=250,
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
    best_pred = _eval_python_template(template, arrays["x"], best_result.x, t=arrays["t"])
    pde_fit = _solve_pde_coefficients(best_pred, arrays)
    candidate = {
        "template": template,
        "params": [float(v) for v in best_result.x],
        "expression": expression,
        "terms": [],
        "target_kind": target_kind,
        "pde_fit": {
            "coefficient_model": "u_t = c_u_xx*u_xx + c_u*u + c_source*f_template",
            "coefficients": pde_fit["coefficients"],
            "rank": pde_fit["rank"],
            "singular_values": pde_fit["singular_values"],
            "identifiability_note": (
                "c_source is an effective source-template coefficient; if f_template includes a free amplitude, "
                "that amplitude and c_source are not separately identifiable."
            ),
        },
        "optimizer": {
            "objective": "direct_pde_residual_with_unknown_pde_coefficients",
            "method": "scipy.optimize.least_squares",
            "n_params": n_params,
            "n_pde_coefficients": 3,
            "fit_subset_points": int(arrays["u_t"].size),
            "cost": best_cost,
            "nfev": int(best_result.nfev),
            "success": bool(best_result.success),
            "message": str(best_result.message),
        },
    }
    evaluation = _evaluate_expression_candidate(candidate, problem, data_root, target_kind=target_kind)
    return {"candidate": candidate, "evaluation": evaluation}


def _source_benchmark_acceptance(evaluation: dict[str, Any], threshold: float) -> dict[str, bool]:
    """Apply the main-branch large_pde benchmark pass shape to source templates.

    Main's template-only path treats coverage/active-harmonic gates as true and
    uses the direct PDE residual threshold as the decisive numeric gate.  The
    current branch intentionally removed harmonic/Fourier prompt hints, so those
    legacy gates remain structural compatibility fields rather than hidden
    truth-derived objectives.
    """

    coverage_pass = True
    active_harmonics_pass = True
    residual_pass = float(evaluation["pde_residual_max_abs"]) < float(threshold)
    return {
        "coverage_pass": coverage_pass,
        "residual_pass": residual_pass,
        "active_harmonics_pass": active_harmonics_pass,
        "pass": bool(coverage_pass and residual_pass and active_harmonics_pass),
    }


def _fit_python_templates(
    templates: list[str],
    problem: str,
    data_root: str,
    threshold: float = BENCHMARK_PDE_RESIDUAL_MAX_ABS_THRESHOLD,
    *,
    target_kind: TargetKind = "fx",
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for index, template in enumerate(templates):
        try:
            fitted = _fit_one_python_template(template, problem, data_root, target_kind=target_kind)
            evaluation = fitted["evaluation"]
            acceptance = _source_benchmark_acceptance(evaluation, threshold)
            results.append(
                {
                    "index": index,
                    "dictionary": {"template": template},
                    "status": "fit",
                    "dictionary_variant": f"{target_kind}_direct_python_expression",
                    "fitted_candidate": fitted["candidate"],
                    "evaluation": evaluation,
                    "acceptance": acceptance,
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
        "benchmark_pass_criteria": {
            **BENCHMARK_PASS_CRITERIA,
            "thresholds": {"pde_residual_max_abs": float(threshold)},
        },
        "fit_mode": f"{target_kind}_direct_pde_residual_expression_unknown_pde_coefficients",
        "objective": "direct_pde_residual_with_unknown_pde_coefficients",
        "results": results,
        "best": best,
    }


def _fit_llm_dictionaries(
    proposal: dict[str, Any],
    problem: str,
    data_root: str,
    threshold: float = BENCHMARK_PDE_RESIDUAL_MAX_ABS_THRESHOLD,
    *,
    target_kind: TargetKind = "fx",
) -> dict[str, Any]:
    """Fit template-only LLM responses with direct PDE residual.

    Invalid individual templates are reported per-template by _fit_python_templates;
    they do not discard other valid templates from the same LLM response.
    """
    if set(proposal) != {"templates"}:
        raise ValueError("LLM response must contain only one key: templates")
    templates = proposal.get("templates")
    if not isinstance(templates, list) or not templates:
        raise ValueError("LLM response must contain a non-empty templates array")
    if len(templates) > 5:
        raise ValueError("LLM response templates array must contain at most 5 entries")
    if not all(isinstance(item, str) for item in templates):
        raise ValueError("LLM response templates must all be strings")
    if target_kind == "gt":
        return _fit_gt_templates(templates, problem, data_root)
    return _fit_python_templates(templates, problem, data_root, threshold, target_kind=target_kind)


def _target_preflight_skip(args: argparse.Namespace, *, target_kind: TargetKind) -> dict[str, Any] | None:
    problem_class = classify_problem(args.problem, args.data_root)
    if target_kind == "gt":
        expected_class = "boundary_g_t"
    else:
        expected_class = "time_dependent_f_xt" if target_kind == "fxt" else "static_f_x"
    if problem_class == expected_class:
        return None
    if target_kind == "gt":
        reason = f"{problem_class} cannot be handled by gt boundary runner"
    else:
        reason = "g(t) boundary forcing is out of scope" if problem_class == "boundary_g_t" else f"{problem_class} cannot be handled by {target_kind} source runner"
    return {
        "problem": args.problem,
        "data_root": str(args.data_root),
        "target_kind": target_kind,
        "run_version": RUN_VERSION,
        "status": "skipped",
        "problem_class": problem_class,
        "reason": reason,
    }


def _llm_command(args: argparse.Namespace, *, target_kind: TargetKind) -> dict[str, Any]:
    skip_payload = _target_preflight_skip(args, target_kind=target_kind)
    if skip_payload is not None:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        suffix = "llm_gt" if target_kind == "gt" else ("llm_fxt" if target_kind == "fxt" else "llm")
        write_json(REPORT_DIR / f"{args.problem}_{suffix}_result.json", skip_payload)
        return skip_payload
    prompt = _llm_prompt_for_kind(target_kind)
    proposal, raw_response = _call_openrouter(args, prompt)
    fitted = _fit_llm_dictionaries(proposal, args.problem, args.data_root, target_kind=target_kind)
    out = {
        "problem": args.problem,
        "data_root": str(args.data_root),
        "target_kind": target_kind,
        "run_version": RUN_VERSION,
        "model": args.model,
        "prompt_leakage_check": "pass",
        "llm_proposal": proposal,
        "fit": fitted,
        "candidate": fitted["best"]["fitted_candidate"],
        "evaluation": fitted["best"]["evaluation"],
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "llm_gt" if target_kind == "gt" else ("llm_fxt" if target_kind == "fxt" else "llm")
    (REPORT_DIR / f"{args.problem}_{suffix}_prompt.txt").write_text(prompt, encoding="utf-8")
    write_json(REPORT_DIR / f"{args.problem}_{suffix}_raw_response.json", json.loads(raw_response))
    write_json(REPORT_DIR / f"{args.problem}_{suffix}_result.json", out)
    return out


def command_llm(args: argparse.Namespace) -> dict[str, Any]:
    return _llm_command(args, target_kind="fx")


def command_llm_fxt(args: argparse.Namespace) -> dict[str, Any]:
    return _llm_command(args, target_kind="fxt")


def command_llm_gt(args: argparse.Namespace) -> dict[str, Any]:
    return _llm_command(args, target_kind="gt")


def _attempt_feedback(iteration: int, proposal: dict[str, Any], fitted: dict[str, Any]) -> dict[str, Any]:
    best = fitted["best"]
    evaluation = best["evaluation"]
    candidate = best["fitted_candidate"]
    acceptance = best.get("acceptance") or {}
    feedback = {
        "iteration": iteration,
        "target_kind": candidate.get("target_kind"),
        "pass": bool(acceptance.get("pass")),
    }
    if candidate.get("target_kind") == "gt":
        feedback.update(
            {
                "direct_pde_residual_max_abs": evaluation["pde_residual_max_abs"],
                "direct_pde_residual_mean_abs": evaluation["pde_residual_mean_abs"],
                "pde_ut_nmse_raw": evaluation["pde_ut_nmse_raw"],
                "left_boundary_residual_max_abs": evaluation["left_boundary_residual_max_abs"],
                "left_boundary_residual_mean_abs": evaluation["left_boundary_residual_mean_abs"],
                "left_boundary_nmse_raw": evaluation["left_boundary_nmse_raw"],
                "combined_residual_mse": evaluation["combined_residual_mse"],
                "pde_residual_pass": bool(acceptance.get("pde_residual_pass")),
                "left_boundary_residual_pass": bool(acceptance.get("left_boundary_residual_pass")),
            }
        )
    else:
        feedback.update(
            {
                "direct_pde_residual_max_abs": evaluation["pde_residual_max_abs"],
                "direct_pde_residual_mean_abs": evaluation["pde_residual_mean_abs"],
                "pde_ut_nmse_raw": evaluation["pde_ut_nmse_raw"],
                "residual_pass": bool(acceptance.get("residual_pass")),
            }
        )
    return feedback


def _evolve_command(args: argparse.Namespace, *, target_kind: TargetKind) -> dict[str, Any]:
    skip_payload = _target_preflight_skip(args, target_kind=target_kind)
    if skip_payload is not None:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        suffix = "evolve_gt" if target_kind == "gt" else ("evolve_fxt" if target_kind == "fxt" else "evolve")
        payload = {
            **skip_payload,
            "model": getattr(args, "model", None),
            "max_iterations": max(1, int(args.max_iterations)),
            "iterations_run": 0,
            "stopped_early": False,
            "prompt_leakage_check": "not_run_skipped",
            "attempts": [],
            "valid_fit_attempts": 0,
            "best_attempt": None,
        }
        write_json(REPORT_DIR / f"{args.problem}_{suffix}_summary.json", payload)
        return payload
    max_iterations = max(1, int(args.max_iterations))
    history: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "evolve_gt" if target_kind == "gt" else ("evolve_fxt" if target_kind == "fxt" else "evolve")

    for iteration in range(1, max_iterations + 1):
        prompt = _llm_prompt_for_kind(target_kind, history)
        (REPORT_DIR / f"{args.problem}_{suffix}_iter{iteration:02d}_prompt.txt").write_text(prompt, encoding="utf-8")
        proposal: dict[str, Any] | None = None
        try:
            proposal, raw_response = _call_openrouter(args, prompt)
            write_json(REPORT_DIR / f"{args.problem}_{suffix}_iter{iteration:02d}_raw_response.json", json.loads(raw_response))
            fitted = _fit_llm_dictionaries(proposal, args.problem, args.data_root, target_kind=target_kind)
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
                "status": "proposal_or_fit_error",
                "error_type": type(exc).__name__,
                "direct_pde_residual_max_abs": None,
                "pass": False,
                "residual_pass": False,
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
        write_json(REPORT_DIR / f"{args.problem}_{suffix}_iter{iteration:02d}_result.json", attempts[-1])
        if attempts[-1].get("fit", {}).get("best", {}).get("acceptance", {}).get("pass"):
            break

    valid_attempts = [attempt for attempt in attempts if "evaluation" in attempt]
    metric = "combined_residual_mse" if target_kind == "gt" else "pde_residual_mse"
    best_attempt = min(valid_attempts, key=lambda item: item["evaluation"][metric]) if valid_attempts else None
    payload = {
        "problem": args.problem,
        "data_root": str(args.data_root),
        "target_kind": target_kind,
        "run_version": RUN_VERSION,
        "model": args.model,
        "max_iterations": max_iterations,
        "iterations_run": len(attempts),
        "stopped_early": bool(attempts[-1].get("fit", {}).get("best", {}).get("acceptance", {}).get("pass")),
        "prompt_leakage_check": "pass",
        "attempts": attempts,
        "valid_fit_attempts": len(valid_attempts),
        "best_attempt": best_attempt,
    }
    write_json(REPORT_DIR / f"{args.problem}_{suffix}_summary.json", payload)
    return payload


def command_evolve(args: argparse.Namespace) -> dict[str, Any]:
    return _evolve_command(args, target_kind="fx")


def command_evolve_fxt(args: argparse.Namespace) -> dict[str, Any]:
    return _evolve_command(args, target_kind="fxt")


def command_evolve_gt(args: argparse.Namespace) -> dict[str, Any]:
    return _evolve_command(args, target_kind="gt")


def command_smoke_gate(args: argparse.Namespace) -> dict[str, Any]:
    load_dotenv_keys()
    prompt = _llm_prompt(args)
    has_credentials = bool(os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("KEY"))
    payload = {
        "problem": args.problem,
        "status": "ready" if has_credentials else "credential_blocked",
        "reason": None if has_credentials else "No OPENROUTER_API_KEY or OPENAI_API_KEY found; deterministic experiments are still valid.",
        "prompt_preview": prompt,
        "leakage_check": "pass",
    }
    write_json(REPORT_DIR / f"{args.problem}_llm_smoke_gate.json", payload)
    return payload


def classify_problem(problem: str, data_root: str | Path) -> str:
    meta = adapter.load_metadata(problem, data_root)
    if meta.get("boundary_conditions") or meta.get("left_forcing"):
        return "boundary_g_t"
    expr = str(((meta.get("f") or meta.get("forcing_term") or {}).get("python") or ""))
    forcing_type = str(meta.get("forcing_type") or "")
    if re.search(r"(?<![A-Za-z0-9_])t(?![A-Za-z0-9_])", expr) or "f(x,t)" in forcing_type:
        return "time_dependent_f_xt"
    if expr:
        return "static_f_x"
    return "unsupported"


def _control_templates_for(problem_class: str) -> list[str]:
    if problem_class == "static_f_x":
        return [
            "np.sin(params[0] * x)",
            "np.exp(params[0] * x)",
            "np.power(x, params[0])",
            "np.sin(params[0] * x) + np.cos(params[1] * x) + np.sin(params[2] * x) + np.cos(params[3] * x)",
        ]
    if problem_class == "time_dependent_f_xt":
        return [
            "np.sin(params[0] * x) * np.exp(params[1] * t)",
            "np.exp(params[0] * x) * np.power(t, params[1])",
            "np.power(x, params[0]) * np.sin(params[1] * t)",
        ]
    if problem_class == "boundary_g_t":
        return [
            "params[0] * np.sin(params[1] * t)",
            "params[0] * np.exp(params[1] * t)",
            "params[0] * np.power(t, params[1])",
        ]
    return []


def command_control_fit(args: argparse.Namespace) -> dict[str, Any]:
    problem_class = classify_problem(args.problem, args.data_root)
    if problem_class == "boundary_g_t":
        payload = {"problem": args.problem, "data_root": str(args.data_root), "status": "skipped", "problem_class": problem_class, "reason": "g(t) boundary forcing is out of scope"}
    elif problem_class not in {"static_f_x", "time_dependent_f_xt"}:
        payload = {"problem": args.problem, "data_root": str(args.data_root), "status": "skipped", "problem_class": problem_class, "reason": "unsupported target class"}
    else:
        target_kind: TargetKind = "fxt" if problem_class == "time_dependent_f_xt" else "fx"
        templates = _control_templates_for(problem_class)
        fit = _fit_python_templates(templates, args.problem, args.data_root, target_kind=target_kind)
        payload = {
            "problem": args.problem,
            "data_root": str(args.data_root),
            "status": "fit",
            "problem_class": problem_class,
            "target_kind": target_kind,
            "run_version": RUN_VERSION,
            "fit": fit,
            "candidate": fit["best"]["fitted_candidate"],
            "evaluation": fit["best"]["evaluation"],
        }
    write_json(REPORT_DIR / f"{args.problem}_control_fit.json", payload)
    return payload


def command_control_fit_gt(args: argparse.Namespace) -> dict[str, Any]:
    problem_class = classify_problem(args.problem, args.data_root)
    if problem_class != "boundary_g_t":
        payload = {
            "problem": args.problem,
            "data_root": str(args.data_root),
            "status": "skipped",
            "problem_class": problem_class,
            "reason": "not a g(t) boundary target",
        }
    else:
        templates = _control_templates_for(problem_class)
        fit = _fit_gt_templates(templates, args.problem, args.data_root)
        payload = {
            "problem": args.problem,
            "data_root": str(args.data_root),
            "status": "fit",
            "problem_class": problem_class,
            "target_kind": "gt",
            "run_version": RUN_VERSION,
            "fit": fit,
            "candidate": fit["best"]["fitted_candidate"],
            "evaluation": fit["best"]["evaluation"],
        }
    write_json(REPORT_DIR / f"{args.problem}_control_fit_gt.json", payload)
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
        "This report is adapter/baseline diagnostics only. LLM recovery conclusions must come from direct-residual result files generated after the invalidation marker.",
    ]
    (REPORT_DIR / f"{problem}_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def command_all(args: argparse.Namespace) -> dict[str, Any]:
    prepare = command_prepare(args)
    baseline = command_baseline(args)
    smoke = command_smoke_gate(args)
    write_markdown_summary(args.problem, prepare, baseline, smoke)
    payload = {"prepare": prepare, "baseline": baseline, "smoke_gate": smoke, "run_version": RUN_VERSION}
    write_json(REPORT_DIR / f"{args.problem}_all_summary.json", payload)
    return payload


def _dataset_roots(root: Path) -> list[Path]:
    return [path for path in sorted(root.iterdir()) if path.is_dir() and (path / "json").exists()]


def command_batch(args: argparse.Namespace) -> dict[str, Any]:
    data_root = Path(args.data_root)
    roots = _dataset_roots(data_root)
    if not roots and (data_root / "json").exists():
        roots = [data_root]
    rows: list[dict[str, Any]] = []
    for root in roots:
        for meta_path in sorted((root / "json").glob("*.json")):
            problem = meta_path.stem
            problem_class = classify_problem(problem, root)
            row: dict[str, Any] = {"dataset": root.name, "problem": problem, "problem_class": problem_class}
            if problem_class == "boundary_g_t":
                row.update({"status": "skipped", "reason": "g(t) boundary forcing is out of scope"})
            elif problem_class not in {"static_f_x", "time_dependent_f_xt"}:
                row.update({"status": "skipped", "reason": "unsupported target class"})
            else:
                target_kind: TargetKind = "fxt" if problem_class == "time_dependent_f_xt" else "fx"
                templates = _control_templates_for(problem_class)
                try:
                    fit = _fit_python_templates(templates, problem, str(root), target_kind=target_kind)
                    best = fit["best"]
                    row.update(
                        {
                            "status": "fit",
                            "target_kind": target_kind,
                            "iterations_run": 0,
                            "f_candidate": best["fitted_candidate"]["expression"],
                            "template": best["fitted_candidate"]["template"],
                            "pde_coefficients": best["evaluation"].get("pde_coefficients"),
                            "direct_pde_residual_max_abs": best["evaluation"]["pde_residual_max_abs"],
                            "direct_pde_residual_mean_abs": best["evaluation"]["pde_residual_mean_abs"],
                            "pass": best["acceptance"]["pass"],
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    row.update({"status": "error", "error": str(exc)})
            rows.append(row)
    payload = {
        "run_version": RUN_VERSION,
        "mode": "direct_residual_control_templates",
        "data_root": str(data_root),
        "old_outputs_invalidated": True,
        "rows": rows,
    }
    write_json(REPORT_DIR / "batch_direct_residual_summary.json", payload)
    _write_batch_report(payload)
    return payload


def command_batch_gt(args: argparse.Namespace) -> dict[str, Any]:
    data_root = Path(args.data_root)
    roots = _dataset_roots(data_root)
    if not roots and (data_root / "json").exists():
        roots = [data_root]
    rows: list[dict[str, Any]] = []
    for root in roots:
        for meta_path in sorted((root / "json").glob("*.json")):
            problem = meta_path.stem
            problem_class = classify_problem(problem, root)
            row: dict[str, Any] = {"dataset": root.name, "problem": problem, "problem_class": problem_class}
            if problem_class != "boundary_g_t":
                row.update({"status": "skipped", "reason": "not a g(t) boundary target"})
            else:
                templates = _control_templates_for(problem_class)
                try:
                    fit = _fit_gt_templates(templates, problem, str(root))
                    best = fit["best"]
                    row.update(
                        {
                            "status": "fit",
                            "target_kind": "gt",
                            "iterations_run": 0,
                            "g_candidate": best["fitted_candidate"]["expression"],
                            "template": best["fitted_candidate"]["template"],
                            "pde_coefficients": best["evaluation"].get("pde_coefficients"),
                            "direct_pde_residual_max_abs": best["evaluation"]["pde_residual_max_abs"],
                            "direct_pde_residual_mean_abs": best["evaluation"]["pde_residual_mean_abs"],
                            "left_boundary_residual_max_abs": best["evaluation"]["left_boundary_residual_max_abs"],
                            "left_boundary_residual_mean_abs": best["evaluation"]["left_boundary_residual_mean_abs"],
                            "right_boundary_residual_max_abs_report_only": best["evaluation"]["right_boundary_residual_max_abs_report_only"],
                            "pass": best["acceptance"]["pass"],
                            "pde_residual_pass": best["acceptance"]["pde_residual_pass"],
                            "left_boundary_residual_pass": best["acceptance"]["left_boundary_residual_pass"],
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    row.update({"status": "error", "error": str(exc)})
            rows.append(row)
    payload = {
        "run_version": RUN_VERSION,
        "mode": "gt_direct_residual_control_templates",
        "data_root": str(data_root),
        "objective": "fit alpha/beta by interior PDE residual and g(t) by left Robin boundary residual",
        "boundary_threshold_note": "left boundary residual uses saved numerical boundary trace; threshold is separate from PDE precision",
        "rows": rows,
    }
    write_json(REPORT_DIR / "batch_gt_direct_residual_summary.json", payload)
    _write_batch_gt_report(payload)
    return payload


def _write_batch_report(payload: dict[str, Any]) -> None:
    lines = [
        "# Direct PDE residual batch report",
        "",
        f"- run version: `{payload['run_version']}`",
        f"- mode: `{payload['mode']}`",
        f"- data root: `{payload['data_root']}`",
        "- old LLM outputs: `invalidated`",
        "",
        "| dataset | problem | class | status | f_candidate | c_u_xx | c_u | c_source | residual max | residual mean | pass |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        coefs = row.get("pde_coefficients") or {}
        lines.append(
            "| {dataset} | {problem} | {problem_class} | {status} | `{f_candidate}` | {cxx} | {cu} | {cs} | {maxv} | {meanv} | {passed} |".format(
                dataset=row.get("dataset", ""),
                problem=row.get("problem", ""),
                problem_class=row.get("problem_class", ""),
                status=row.get("status", ""),
                f_candidate=str(row.get("f_candidate", row.get("reason", row.get("error", "")))).replace("|", "\\|"),
                cxx=f"{coefs['u_xx']:.6e}" if "u_xx" in coefs else "",
                cu=f"{coefs['u']:.6e}" if "u" in coefs else "",
                cs=f"{coefs['source']:.6e}" if "source" in coefs else "",
                maxv=f"{row['direct_pde_residual_max_abs']:.6e}" if "direct_pde_residual_max_abs" in row else "",
                meanv=f"{row['direct_pde_residual_mean_abs']:.6e}" if "direct_pde_residual_mean_abs" in row else "",
                passed=row.get("pass", ""),
            )
        )
    (REPORT_DIR / "batch_direct_residual_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_batch_gt_report(payload: dict[str, Any]) -> None:
    lines = [
        "# g(t) boundary direct residual batch report",
        "",
        f"- run version: `{payload['run_version']}`",
        f"- mode: `{payload['mode']}`",
        f"- data root: `{payload['data_root']}`",
        f"- objective: `{payload['objective']}`",
        f"- note: `{payload['boundary_threshold_note']}`",
        "",
        "| dataset | problem | status | g_candidate | alpha | beta | PDE residual max | left boundary residual max | right boundary max report-only | pass |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        coefs = row.get("pde_coefficients") or {}
        lines.append(
            "| {dataset} | {problem} | {status} | `{g_candidate}` | {alpha} | {beta} | {pde_max} | {left_max} | {right_max} | {passed} |".format(
                dataset=row.get("dataset", ""),
                problem=row.get("problem", ""),
                status=row.get("status", ""),
                g_candidate=str(row.get("g_candidate", row.get("reason", row.get("error", "")))).replace("|", "\\|"),
                alpha=f"{coefs['alpha']:.6e}" if "alpha" in coefs else "",
                beta=f"{coefs['beta']:.6e}" if "beta" in coefs else "",
                pde_max=f"{row['direct_pde_residual_max_abs']:.6e}" if "direct_pde_residual_max_abs" in row else "",
                left_max=f"{row['left_boundary_residual_max_abs']:.6e}" if "left_boundary_residual_max_abs" in row else "",
                right_max=f"{row['right_boundary_residual_max_abs_report_only']:.6e}" if "right_boundary_residual_max_abs_report_only" in row else "",
                passed=row.get("pass", ""),
            )
        )
    (REPORT_DIR / "batch_gt_direct_residual_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "invalidate",
            "prepare",
            "baseline",
            "smoke-gate",
            "llm",
            "llm-fxt",
            "llm-gt",
            "evolve",
            "evolve-fxt",
            "evolve-gt",
            "control-fit",
            "control-fit-gt",
            "all",
            "batch",
            "batch-gt",
        ],
    )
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
    if args.command == "invalidate":
        payload = command_invalidate(args)
    elif args.command == "prepare":
        payload = command_prepare(args)
    elif args.command == "baseline":
        payload = command_baseline(args)
    elif args.command == "smoke-gate":
        payload = command_smoke_gate(args)
    elif args.command == "llm":
        payload = command_llm(args)
    elif args.command == "llm-fxt":
        payload = command_llm_fxt(args)
    elif args.command == "llm-gt":
        payload = command_llm_gt(args)
    elif args.command == "evolve":
        payload = command_evolve(args)
    elif args.command == "evolve-fxt":
        payload = command_evolve_fxt(args)
    elif args.command == "evolve-gt":
        payload = command_evolve_gt(args)
    elif args.command == "control-fit":
        payload = command_control_fit(args)
    elif args.command == "control-fit-gt":
        payload = command_control_fit_gt(args)
    elif args.command == "batch":
        payload = command_batch(args)
    elif args.command == "batch-gt":
        payload = command_batch_gt(args)
    else:
        payload = command_all(args)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
