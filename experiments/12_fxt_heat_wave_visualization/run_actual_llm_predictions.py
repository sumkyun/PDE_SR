#!/usr/bin/env python3
"""Run actual OpenRouter LLM-guided source predictions for the six-panel benchmark.

The LLM does not receive true ``f`` or the hidden source-family label.  It sees
only observed ``u(t,x)``, known PDE parameters, and a small table of residual
samples estimated from the observed PDE trajectory.  The model selects basis
terms from an allow-list; coefficients are then fitted locally on the residual
estimate and saved as ``{arm}__f_hat`` / ``{arm}__q_hat`` in the existing
per-case prediction NPZ files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE_ROOT = REPO_ROOT / "experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "experiments/11_fxt_heat_wave_100_experiments/results_v1"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments/12_fxt_heat_wave_visualization/actual_llm_openrouter"
DEFAULT_ARM = "actual_llm_openrouter"
DEFAULT_MODEL = "google/gemini-2.5-flash-lite"
REPRESENTATIVE_8 = (
    "HFXTW_0001",
    "HFXTW_0002",
    "HFXTW_0003",
    "HFXTW_0004",
    "WFXTW_0001",
    "WFXTW_0002",
    "WFXTW_0003",
    "WFXTW_0004",
)
CASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
EPS = 1.0e-12


@dataclass(frozen=True)
class CaseArrays:
    case_id: str
    t: np.ndarray
    x: np.ndarray
    u: np.ndarray
    train_mask: np.ndarray
    metadata: dict[str, Any]
    suite_path: Path
    pred_path: Path


@dataclass(frozen=True)
class BasisTerm:
    name: str
    description: str
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _openrouter_key() -> str:
    _load_dotenv()
    key = (
        os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPEN_ROUTER_API_KEY")
        or os.environ.get("KEY")
    )
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY / OPEN_ROUTER_API_KEY / KEY not found")
    return key


def validate_case_id(case_id: str) -> str:
    if not isinstance(case_id, str) or not case_id or case_id != case_id.strip():
        raise ValueError(f"unsafe case_id {case_id!r}")
    if not CASE_ID_PATTERN.fullmatch(case_id):
        raise ValueError(f"unsafe case_id {case_id!r}")
    return case_id


def _metadata_from_npz(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        value = value.item() if value.shape == () else value.tolist()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    data = json.loads(str(value))
    if not isinstance(data, dict):
        raise ValueError("metadata_json must decode to object")
    return data


def load_case(suite_root: Path, results_root: Path, case_id: str) -> CaseArrays:
    case_id = validate_case_id(case_id)
    suite_path = suite_root / "npz" / f"{case_id}.npz"
    pred_path = results_root / "per_case_predictions" / f"{case_id}.npz"
    with np.load(suite_path, allow_pickle=False) as data:
        t = np.asarray(data["t"], dtype=float)
        x = np.asarray(data["x"], dtype=float)
        u = np.asarray(data["u_forced"], dtype=float)
        train_mask = np.asarray(data["train_mask"], dtype=bool)
        metadata = _metadata_from_npz(data["metadata_json"])
    return CaseArrays(case_id, t, x, u, train_mask, metadata, suite_path, pred_path)


def _second_derivative_x(u: np.ndarray, x: np.ndarray) -> np.ndarray:
    dx = float(x[1] - x[0])
    out = np.zeros_like(u, dtype=float)
    out[:, 1:-1] = (u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]) / (dx * dx)
    out[:, 0] = out[:, 1]
    out[:, -1] = out[:, -2]
    return out


def residual_f_estimate(case: CaseArrays) -> np.ndarray:
    params = case.metadata.get("parameters") or {}
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    gamma = float(params["gamma"])
    kind = str(case.metadata["equation_kind"])
    if kind == "heat":
        time_op = np.gradient(case.u, case.t, axis=0, edge_order=2)
    elif kind == "wave":
        u_t = np.gradient(case.u, case.t, axis=0, edge_order=2)
        time_op = np.gradient(u_t, case.t, axis=0, edge_order=2)
    else:
        raise ValueError(f"unsupported equation_kind {kind!r}")
    q_hat = time_op - alpha * _second_derivative_x(case.u, case.x) - beta * case.u
    return q_hat / gamma


def basis_terms() -> dict[str, BasisTerm]:
    pi = math.pi

    def gx(center: float, width: float = 0.13) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return lambda _t, x: np.exp(-((x - center) ** 2) / (2.0 * width * width))

    def gt(center: float, width: float = 0.22) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return lambda t, _x: np.exp(-((t - center) ** 2) / (2.0 * width * width))

    terms = [
        BasisTerm("const", "constant offset", lambda t, x: np.ones_like(t + x)),
        BasisTerm("t", "linear time", lambda t, _x: t),
        BasisTerm("x", "linear space", lambda _t, x: x),
        BasisTerm("t2", "quadratic time", lambda t, _x: t**2),
        BasisTerm("x2", "quadratic space", lambda _t, x: x**2),
        BasisTerm("tx", "time-space product", lambda t, x: t * x),
        BasisTerm("t3", "cubic time", lambda t, _x: t**3),
        BasisTerm("x3", "cubic space", lambda _t, x: x**3),
        BasisTerm("sin_pi_x", "sin(pi*x)", lambda _t, x: np.sin(pi * x)),
        BasisTerm("cos_pi_x", "cos(pi*x)", lambda _t, x: np.cos(pi * x)),
        BasisTerm("sin_2pi_x", "sin(2*pi*x)", lambda _t, x: np.sin(2 * pi * x)),
        BasisTerm("cos_2pi_x", "cos(2*pi*x)", lambda _t, x: np.cos(2 * pi * x)),
        BasisTerm("sin_3pi_x", "sin(3*pi*x)", lambda _t, x: np.sin(3 * pi * x)),
        BasisTerm("cos_3pi_x", "cos(3*pi*x)", lambda _t, x: np.cos(3 * pi * x)),
        BasisTerm("sin_pi_t", "sin(pi*t)", lambda t, _x: np.sin(pi * t)),
        BasisTerm("cos_pi_t", "cos(pi*t)", lambda t, _x: np.cos(pi * t)),
        BasisTerm("sin_2pi_t", "sin(2*pi*t)", lambda t, _x: np.sin(2 * pi * t)),
        BasisTerm("cos_2pi_t", "cos(2*pi*t)", lambda t, _x: np.cos(2 * pi * t)),
        BasisTerm("sin_pi_x_cos_pi_t", "sin(pi*x)*cos(pi*t)", lambda t, x: np.sin(pi * x) * np.cos(pi * t)),
        BasisTerm("cos_pi_x_sin_pi_t", "cos(pi*x)*sin(pi*t)", lambda t, x: np.cos(pi * x) * np.sin(pi * t)),
        BasisTerm("sin_2pi_x_cos_pi_t", "sin(2*pi*x)*cos(pi*t)", lambda t, x: np.sin(2 * pi * x) * np.cos(pi * t)),
        BasisTerm("cos_2pi_x_sin_2pi_t", "cos(2*pi*x)*sin(2*pi*t)", lambda t, x: np.cos(2 * pi * x) * np.sin(2 * pi * t)),
        BasisTerm("gauss_x_025", "localized bump near x=0.25", gx(0.25)),
        BasisTerm("gauss_x_050", "localized bump near x=0.50", gx(0.50)),
        BasisTerm("gauss_x_075", "localized bump near x=0.75", gx(0.75)),
        BasisTerm("gauss_t_040", "localized bump near t=0.40", gt(0.40)),
        BasisTerm("gauss_t_080", "localized bump near t=0.80", gt(0.80)),
        BasisTerm("gauss_t_120", "localized bump near t=1.20", gt(1.20)),
        BasisTerm("gauss_x_025_t_040", "localized bump near x=0.25,t=0.40", lambda t, x: gx(0.25)(t, x) * gt(0.40)(t, x)),
        BasisTerm("gauss_x_050_t_080", "localized bump near x=0.50,t=0.80", lambda t, x: gx(0.50)(t, x) * gt(0.80)(t, x)),
        BasisTerm("gauss_x_075_t_120", "localized bump near x=0.75,t=1.20", lambda t, x: gx(0.75)(t, x) * gt(1.20)(t, x)),
    ]
    return {term.name: term for term in terms}


def _grid(case: CaseArrays) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(case.t, case.x, indexing="ij")


def design_matrix(names: Sequence[str], case: CaseArrays) -> np.ndarray:
    terms = basis_terms()
    t_grid, x_grid = _grid(case)
    cols = [np.asarray(terms[name].fn(t_grid, x_grid), dtype=float).reshape(-1) for name in names]
    return np.column_stack(cols)


def _fit_coefficients(case: CaseArrays, selected_terms: Sequence[str], f_est: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    t_grid, _x_grid = _grid(case)
    train_time = np.asarray(case.train_mask, dtype=bool)
    interior_x = np.zeros(case.x.shape, dtype=bool)
    interior_x[1:-1] = True
    fit_mask = (train_time[:, None] & interior_x[None, :]).reshape(-1)
    full_phi = design_matrix(selected_terms, case)
    phi = full_phi[fit_mask]
    y = np.asarray(f_est, dtype=float).reshape(-1)[fit_mask]
    finite = np.all(np.isfinite(phi), axis=1) & np.isfinite(y)
    phi = phi[finite]
    y = y[finite]
    if phi.shape[0] <= phi.shape[1]:
        raise ValueError(f"not enough fit samples for {case.case_id}: {phi.shape}")
    ridge = 1.0e-8
    lhs = phi.T @ phi + ridge * np.eye(phi.shape[1])
    rhs = phi.T @ y
    coef = np.linalg.solve(lhs, rhs)
    f_hat = (full_phi @ coef).reshape(t_grid.shape)
    residual = y - phi @ coef
    rel_l2 = float(np.linalg.norm(residual) / max(np.linalg.norm(y), EPS))
    return coef, f_hat, {"fit_rel_l2_to_residual_estimate": rel_l2, "fit_samples": float(y.size)}


def _sample_table(case: CaseArrays, f_est: np.ndarray, max_rows: int = 32) -> list[dict[str, float]]:
    train_indices = np.flatnonzero(case.train_mask)
    if train_indices.size == 0:
        train_indices = np.arange(case.t.size)
    t_pick = np.linspace(0, train_indices.size - 1, min(8, train_indices.size)).round().astype(int)
    x_pick = np.linspace(1, case.x.size - 2, 4).round().astype(int)
    rows: list[dict[str, float]] = []
    for ti_index in t_pick:
        ti = int(train_indices[int(ti_index)])
        for xi in x_pick:
            rows.append(
                {
                    "t": round(float(case.t[ti]), 5),
                    "x": round(float(case.x[int(xi)]), 5),
                    "residual_f_est": round(float(f_est[ti, int(xi)]), 6),
                }
            )
            if len(rows) >= max_rows:
                return rows
    return rows


def build_prompt(case: CaseArrays, f_est: np.ndarray) -> str:
    terms = basis_terms()
    params = case.metadata.get("parameters") or {}
    train_values = f_est[np.asarray(case.train_mask, dtype=bool), 1:-1]
    stats = {
        "mean": round(float(np.mean(train_values)), 6),
        "std": round(float(np.std(train_values)), 6),
        "min": round(float(np.min(train_values)), 6),
        "max": round(float(np.max(train_values)), 6),
    }
    allowed = [{"name": name, "description": term.description} for name, term in terms.items()]
    payload = {
        "task": "Select basis terms for f_hat(t,x) from observed PDE residual samples. Return strict JSON only.",
        "case_id": case.case_id,
        "equation_kind": case.metadata.get("equation_kind"),
        "pde_parameters": {k: params.get(k) for k in ("alpha", "beta", "gamma")},
        "grid": {
            "t_min": float(case.t[0]),
            "t_max": float(case.t[-1]),
            "x_min": float(case.x[0]),
            "x_max": float(case.x[-1]),
            "n_t": int(case.t.size),
            "n_x": int(case.x.size),
        },
        "residual_f_estimate_stats_train_interior": stats,
        "residual_f_estimate_samples": _sample_table(case, f_est),
        "allowed_terms": allowed,
        "instructions": [
            "Do not invent term names; choose only from allowed_terms.name.",
            "Do not use hidden source family labels or true f; they are not provided.",
            "Choose 3 to 10 terms that best explain the residual samples.",
            "Prefer simpler terms unless localized or oscillatory samples require otherwise.",
        ],
        "required_json_schema": {
            "selected_terms": ["term_name_1", "term_name_2"],
            "reason": "short reason",
            "confidence": 0.0,
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(stripped[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON is not an object")
    return data


def call_openrouter(*, model: str, prompt: str, api_key: str, timeout: int, temperature: float, max_tokens: int) -> tuple[dict[str, Any], dict[str, Any]]:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a careful PDE source-recovery assistant. Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost/pdesr",
            "X-Title": "PDE_SR actual LLM benchmark visualization",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_text = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body_text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {body_text[:800]}") from exc
    raw = json.loads(raw_text)
    content = raw["choices"][0]["message"]["content"]
    return _extract_json_object(content), raw


def _valid_selected_terms(response: Mapping[str, Any]) -> list[str]:
    allowed = basis_terms()
    raw_terms = response.get("selected_terms")
    if not isinstance(raw_terms, list):
        return []
    out: list[str] = []
    for value in raw_terms:
        term = str(value).strip()
        if term in allowed and term not in out:
            out.append(term)
    return out[:10]


def append_prediction_keys(pred_path: Path, *, arm: str, f_hat: np.ndarray, q_hat: np.ndarray) -> None:
    with np.load(pred_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays[f"{arm}__f_hat"] = np.asarray(f_hat, dtype=float)
    arrays[f"{arm}__q_hat"] = np.asarray(q_hat, dtype=float)
    np.savez_compressed(pred_path, **arrays)


def run_case(case: CaseArrays, *, api_key: str, model: str, arm: str, output_dir: Path, timeout: int, temperature: float, max_tokens: int, retries: int) -> dict[str, Any]:
    f_est = residual_f_estimate(case)
    prompt = build_prompt(case, f_est)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "prompts").mkdir(exist_ok=True)
    (output_dir / "raw_responses").mkdir(exist_ok=True)
    (output_dir / "prompts" / f"{case.case_id}.json").write_text(prompt + "\n", encoding="utf-8")

    response: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None
    selected_terms: list[str] = []
    last_error = None
    for attempt in range(1, retries + 2):
        try:
            response, raw = call_openrouter(
                model=model,
                prompt=prompt,
                api_key=api_key,
                timeout=timeout,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            selected_terms = _valid_selected_terms(response)
            if len(selected_terms) >= 1:
                break
            last_error = f"no valid selected_terms in response: {response}"
        except Exception as exc:  # noqa: BLE001 - preserve exact API/parse failure for artifact
            last_error = str(exc)
        if attempt <= retries:
            time.sleep(2.0 * attempt)
    if response is None or raw is None or not selected_terms:
        raise RuntimeError(f"LLM failed for {case.case_id}: {last_error}")

    coef, f_hat, fit_info = _fit_coefficients(case, selected_terms, f_est)
    gamma = float((case.metadata.get("parameters") or {})["gamma"])
    q_hat = gamma * f_hat
    append_prediction_keys(case.pred_path, arm=arm, f_hat=f_hat, q_hat=q_hat)

    raw_safe = {
        "model": raw.get("model"),
        "usage": raw.get("usage"),
        "choices": raw.get("choices"),
        "created": raw.get("created"),
        "id": raw.get("id"),
    }
    (output_dir / "raw_responses" / f"{case.case_id}.json").write_text(
        json.dumps(raw_safe, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result = {
        "case_id": case.case_id,
        "equation_kind": case.metadata.get("equation_kind"),
        "arm": arm,
        "model_requested": model,
        "model_returned": raw.get("model"),
        "selected_terms": selected_terms,
        "coefficients": [float(v) for v in coef],
        "llm_response": response,
        "fit": fit_info,
        "prediction_path": str(case.pred_path),
        "f_hat_range": [float(np.min(f_hat)), float(np.max(f_hat))],
        "q_hat_range": [float(np.min(q_hat)), float(np.max(q_hat))],
    }
    (output_dir / f"{case.case_id}_prediction.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, default=DEFAULT_SUITE_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--arm", default=DEFAULT_ARM)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--case-id", action="append", help="repeatable or comma-separated; defaults to representative 8")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--retries", type=int, default=1)
    return parser.parse_args(argv)


def _case_ids(args: argparse.Namespace) -> list[str]:
    if not args.case_id:
        return list(REPRESENTATIVE_8)
    out: list[str] = []
    for value in args.case_id:
        for part in value.split(","):
            if part.strip():
                out.append(validate_case_id(part.strip()))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = _openrouter_key()
    case_ids = _case_ids(args)
    results: list[dict[str, Any]] = []
    for case_id in case_ids:
        case = load_case(args.suite_root, args.results_root, case_id)
        result = run_case(
            case,
            api_key=api_key,
            model=args.model,
            arm=args.arm,
            output_dir=args.output_dir,
            timeout=args.timeout,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            retries=args.retries,
        )
        print(json.dumps({"case_id": case_id, "selected_terms": result["selected_terms"], "fit": result["fit"]}, sort_keys=True), flush=True)
        results.append(result)
    manifest = {
        "created_at": _utc_now(),
        "arm": args.arm,
        "model": args.model,
        "suite_root": str(args.suite_root),
        "results_root": str(args.results_root),
        "case_ids": case_ids,
        "results": results,
        "notes": "Actual OpenRouter LLM calls selected basis terms from observed residual samples; coefficients fitted locally without true f/source-family prompt leakage.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "actual_llm_openrouter_predictions.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "cases": case_ids, "arm": args.arm}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
