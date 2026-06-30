#!/usr/bin/env python3
"""Run a formula-match-first smoke experiment on the strict f(t,x) heat suite.

Search objective: NMSE on the derivative-arm-implied f_hat target.
Final reporting priority: f-expression match (support/missing/extra/coefficient
comparison), with NMSE retained as secondary evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

STRICT_VERSION = "strict_fxt_heat_v1"
DEFAULT_SUITE_ROOT = Path(__file__).resolve().parent / "suite_v1"
DEFAULT_OUTPUT_SUBDIR = "formula_match_experiment"
DEFAULT_ARMS = (
    "oracle_derivatives",
    "raw_finite_difference",
    "smoothed_finite_difference",
    "nn_pinn_ad_surrogate",
    "joint_forward_baseline",
)
PRIMARY_METRIC = "f_expression_match"
SEARCH_OBJECTIVE = "nmse"


@dataclass(frozen=True)
class Term:
    label: str
    expression: str
    match_key: str
    values: np.ndarray


EXPECTED_SUPPORT: dict[str, dict[str, Any]] = {
    "HFXT_POLY_001": {
        "keys": {"poly_base", "poly_t", "poly_t2"},
        "coefficients": {"poly_base": 4.8, "poly_t": 4.8 * 0.35, "poly_t2": 4.8 * 0.18},
    },
    "HFXT_FOURIER_001": {
        "keys": {"fourier_sin_pi_const", "fourier_sin_pi_sin_2pit", "fourier_sin_3pi_cos_1p5pit"},
        "coefficients": {
            "fourier_sin_pi_const": 1.7 * 1.1,
            "fourier_sin_pi_sin_2pit": 1.7,
            "fourier_sin_3pi_cos_1p5pit": 0.65,
        },
    },
    "HFXT_LOCALIZED_001": {
        "keys": {"localized_train_bump", "localized_ood_bump"},
        "coefficients": {"localized_train_bump": 6.0, "localized_ood_bump": -4.2},
    },
    "HFXT_MIXED_001": {
        "keys": {"mixed_envelope_const", "mixed_envelope_t", "mixed_envelope_sin_2p5pit", "mixed_cross_sin"},
        "coefficients": {
            "mixed_envelope_const": 4.2 * 1.2,
            "mixed_envelope_t": 4.2 * 0.45,
            "mixed_envelope_sin_2p5pit": 4.2 * 0.55,
            "mixed_cross_sin": 0.42,
        },
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _nmse(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if mask is not None:
        pred = pred[mask]
        truth = truth[mask]
    denom = float(np.mean(truth**2))
    if denom <= 1e-20:
        return float(np.mean((pred - truth) ** 2))
    return float(np.mean((pred - truth) ** 2) / denom)


def _safe_rel_error(estimate: float, truth: float) -> float | None:
    if abs(truth) <= 1e-12:
        return None
    return float(abs(estimate - truth) / abs(truth))


def _load_case(suite_root: Path, case_id: str) -> dict[str, Any]:
    npz_path = suite_root / "npz" / f"{case_id}.npz"
    json_path = suite_root / "json" / f"{case_id}.json"
    with np.load(npz_path, allow_pickle=False) as raw:
        data = {key: np.asarray(raw[key]) for key in raw.files if key != "metadata_json"}
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    return {"case": case_id, "npz_path": npz_path, "meta": meta, **data}


def _case_ids(suite_root: Path) -> list[str]:
    summary = json.loads((suite_root / "summary.json").read_text(encoding="utf-8"))
    return [str(row["name"]) for row in summary.get("accepted", [])]


def _candidate_terms(t: np.ndarray, x: np.ndarray) -> list[Term]:
    pi = math.pi
    tt, xx = np.meshgrid(t, x, indexing="ij")
    envelope_tilt = xx * (1.0 - xx) * (1.0 + 0.45 * (xx - 0.5))
    mixed_envelope = xx * (1.0 - xx) * (1.0 + 0.25 * np.cos(2.0 * pi * xx))
    bump_train = xx * (1.0 - xx) * np.exp(-((tt - 0.52) ** 2 / 0.055 + (xx - 0.32) ** 2 / 0.030))
    bump_ood = xx * (1.0 - xx) * np.exp(-((tt - 1.18) ** 2 / 0.075 + (xx - 0.70) ** 2 / 0.045))
    terms = [
        Term("poly_base", "x*(1-x)*(1+0.45*(x-0.5))", "poly_base", envelope_tilt),
        Term("poly_t", "t*x*(1-x)*(1+0.45*(x-0.5))", "poly_t", tt * envelope_tilt),
        Term("poly_t2", "t^2*x*(1-x)*(1+0.45*(x-0.5))", "poly_t2", tt**2 * envelope_tilt),
        Term("fourier_sin_pi_const", "sin(pi*x)", "fourier_sin_pi_const", np.sin(pi * xx)),
        Term("fourier_sin_pi_sin_2pit", "sin(pi*x)*sin(2*pi*t)", "fourier_sin_pi_sin_2pit", np.sin(pi * xx) * np.sin(2.0 * pi * tt)),
        Term("fourier_sin_3pi_cos_1p5pit", "sin(3*pi*x)*cos(1.5*pi*t)", "fourier_sin_3pi_cos_1p5pit", np.sin(3.0 * pi * xx) * np.cos(1.5 * pi * tt)),
        Term("localized_train_bump", "x*(1-x)*exp(-((t-0.52)^2/0.055+(x-0.32)^2/0.030))", "localized_train_bump", bump_train),
        Term("localized_ood_bump", "x*(1-x)*exp(-((t-1.18)^2/0.075+(x-0.70)^2/0.045))", "localized_ood_bump", bump_ood),
        Term("mixed_envelope_const", "x*(1-x)*(1+0.25*cos(2*pi*x))", "mixed_envelope_const", mixed_envelope),
        Term("mixed_envelope_t", "t*x*(1-x)*(1+0.25*cos(2*pi*x))", "mixed_envelope_t", tt * mixed_envelope),
        Term("mixed_envelope_sin_2p5pit", "sin(2.5*pi*t)*x*(1-x)*(1+0.25*cos(2*pi*x))", "mixed_envelope_sin_2p5pit", np.sin(2.5 * pi * tt) * mixed_envelope),
        Term("mixed_cross_sin", "sin(2*pi*x)*sin(pi*t)", "mixed_cross_sin", np.sin(2.0 * pi * xx) * np.sin(pi * tt)),
        # Generic extra distractors for honest missing/extra reporting.
        Term("extra_const", "1", "extra_const", np.ones_like(tt)),
        Term("extra_t", "t", "extra_t", tt),
        Term("extra_x", "x", "extra_x", xx),
        Term("extra_sin_2pi_x", "sin(2*pi*x)", "extra_sin_2pi_x", np.sin(2.0 * pi * xx)),
        Term("extra_cos_2pi_t", "cos(2*pi*t)", "extra_cos_2pi_t", np.cos(2.0 * pi * tt)),
    ]
    return terms


def _fit_coefficients(terms: Sequence[Term], y: np.ndarray, mask: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray]:
    if not terms:
        return np.zeros(0, dtype=float), np.zeros_like(y, dtype=float)
    design = np.stack([term.values[mask].reshape(-1) for term in terms], axis=1)
    target = y[mask].reshape(-1)
    if ridge > 0:
        lhs = design.T @ design + ridge * np.eye(design.shape[1])
        rhs = design.T @ target
        coef = np.linalg.solve(lhs, rhs)
    else:
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
    pred = np.zeros_like(y, dtype=float)
    for c, term in zip(coef, terms):
        pred = pred + float(c) * term.values
    return coef.astype(float), pred


def greedy_nmse_search(
    target: np.ndarray,
    train_mask: np.ndarray,
    terms: Sequence[Term],
    *,
    max_terms: int = 5,
    ridge: float = 1e-8,
    min_improvement: float = 1e-6,
) -> dict[str, Any]:
    selected: list[Term] = []
    remaining = list(terms)
    trace: list[dict[str, Any]] = []
    best_pred = np.zeros_like(target, dtype=float)
    best_coef = np.zeros(0, dtype=float)
    previous_score = _nmse(best_pred, target, train_mask)
    for iteration in range(1, max_terms + 1):
        best: tuple[float, Term, np.ndarray, np.ndarray] | None = None
        for term in remaining:
            trial_terms = [*selected, term]
            coef, pred = _fit_coefficients(trial_terms, target, train_mask, ridge)
            score = _nmse(pred, target, train_mask)
            if best is None or score < best[0]:
                best = (score, term, coef, pred)
        if best is None:
            break
        score, term, coef, pred = best
        if selected and previous_score - score < min_improvement:
            break
        selected.append(term)
        remaining = [item for item in remaining if item.label != term.label]
        best_coef = coef
        best_pred = pred
        previous_score = score
        trace.append({"iteration": iteration, "selected_term": term.label, "selected_expression": term.expression, "train_nmse_objective": score})
    return {"selected_terms": selected, "coefficients": best_coef, "prediction": best_pred, "trace": trace}


def _arm_target(suite_root: Path, case: Mapping[str, Any], arm: str) -> tuple[np.ndarray, dict[str, Any]]:
    u = np.asarray(case["u"], dtype=float)
    meta = case["meta"]
    alpha = float(meta["alpha"])
    beta = float(meta["beta"])
    gamma = float(meta["gamma"])
    if arm == "joint_forward_baseline":
        return np.zeros_like(u, dtype=float), {"uses_derivative_target": False, "parameter_source": "none", "target_source": "zero_f_hat_baseline"}
    arm_path = suite_root / "derivative_arms" / str(case["case"]) / f"{arm}.npz"
    with np.load(arm_path, allow_pickle=False) as raw:
        u_t = np.asarray(raw["u_t"], dtype=float)
        u_xx = np.asarray(raw["u_xx"], dtype=float)
    target = (u_t - alpha * u_xx - beta * u) / gamma
    return target, {
        "uses_derivative_target": arm == "oracle_derivatives",
        "parameter_source": "evaluator_solver_config_after_arm_outputs_frozen",
        "target_source": str(arm_path.relative_to(suite_root)),
    }


def _formula_string(terms: Sequence[Term], coefficients: np.ndarray) -> str:
    if len(terms) == 0:
        return "0"
    chunks = []
    for coef, term in zip(coefficients, terms):
        chunks.append(f"{float(coef):+.6g}*({term.expression})")
    return " ".join(chunks).lstrip("+") or "0"


def _support_report(case_id: str, terms: Sequence[Term], coefficients: np.ndarray) -> dict[str, Any]:
    expected = EXPECTED_SUPPORT.get(case_id, {"keys": set(), "coefficients": {}})
    expected_keys = set(expected["keys"])
    selected_keys = {term.match_key for term in terms}
    matched = selected_keys & expected_keys
    missing = expected_keys - selected_keys
    extra = selected_keys - expected_keys
    precision = float(len(matched) / len(selected_keys)) if selected_keys else 0.0
    recall = float(len(matched) / len(expected_keys)) if expected_keys else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
    by_key = {term.match_key: float(coef) for term, coef in zip(terms, coefficients)}
    comparisons = []
    for key in sorted(matched):
        truth = float(expected["coefficients"].get(key, 0.0))
        estimate = by_key[key]
        comparisons.append(
            {
                "term": key,
                "estimated_coefficient": estimate,
                "true_coefficient": truth,
                "relative_error": _safe_rel_error(estimate, truth),
            }
        )
    return {
        "expected_terms": sorted(expected_keys),
        "selected_terms": sorted(selected_keys),
        "matched_terms": sorted(matched),
        "missing_terms": sorted(missing),
        "extra_terms": sorted(extra),
        "support_precision": precision,
        "support_recall": recall,
        "support_f1": f1,
        "coefficient_comparison": comparisons,
    }


def _split_masks(case: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        "train": np.asarray(case["train_mask"], dtype=bool)[:, None] & np.ones_like(case["u"], dtype=bool),
        "test_id": np.asarray(case["id_test_mask"], dtype=bool)[:, None] & np.ones_like(case["u"], dtype=bool),
        "test_ood": np.asarray(case["ood_mask"], dtype=bool)[:, None] & np.ones_like(case["u"], dtype=bool),
    }


def run_formula_match_experiment(
    suite_root: Path = DEFAULT_SUITE_ROOT,
    *,
    output_dir: Path | None = None,
    arms: Sequence[str] = DEFAULT_ARMS,
    max_terms: int = 5,
    ridge: float = 1e-8,
    min_improvement: float = 1e-6,
    max_cases: int | None = None,
    update_suite_summary: bool = True,
) -> dict[str, Any]:
    suite_root = Path(suite_root)
    output_dir = Path(output_dir) if output_dir is not None else suite_root / DEFAULT_OUTPUT_SUBDIR
    case_ids = _case_ids(suite_root)
    if max_cases is not None:
        case_ids = case_ids[: int(max_cases)]
    rows: list[dict[str, Any]] = []
    iteration_rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        case = _load_case(suite_root, case_id)
        terms = _candidate_terms(np.asarray(case["t"], dtype=float), np.asarray(case["x"], dtype=float))
        masks = _split_masks(case)
        true_f = np.asarray(case["f"], dtype=float)
        true_formula = str(case["meta"].get("source_formula", ""))
        for arm in arms:
            target, target_meta = _arm_target(suite_root, case, arm)
            if arm == "joint_forward_baseline":
                selected_terms: list[Term] = []
                coefficients = np.zeros(0, dtype=float)
                pred = target
                trace: list[dict[str, Any]] = []
            else:
                result = greedy_nmse_search(target, masks["train"], terms, max_terms=max_terms, ridge=ridge, min_improvement=min_improvement)
                selected_terms = list(result["selected_terms"])
                coefficients = np.asarray(result["coefficients"], dtype=float)
                pred = np.asarray(result["prediction"], dtype=float)
                trace = list(result["trace"])
            support = _support_report(case_id, selected_terms, coefficients)
            row = {
                "case": case_id,
                "arm": arm,
                "primary_metric": PRIMARY_METRIC,
                "search_objective": SEARCH_OBJECTIVE,
                "nmse_is_secondary_final_evidence": True,
                "true_formula": true_formula,
                "candidate_formula": _formula_string(selected_terms, coefficients),
                **support,
                "train_target_nmse_objective": _nmse(pred, target, masks["train"]),
                "test_id_target_nmse_objective": _nmse(pred, target, masks["test_id"]),
                "test_ood_target_nmse_objective": _nmse(pred, target, masks["test_ood"]),
                "train_f_nmse_secondary": _nmse(pred, true_f, masks["train"]),
                "test_id_f_nmse_secondary": _nmse(pred, true_f, masks["test_id"]),
                "test_ood_f_nmse_secondary": _nmse(pred, true_f, masks["test_ood"]),
                **target_meta,
            }
            rows.append(row)
            for trace_row in trace:
                iteration_rows.append({"case": case_id, "arm": arm, **trace_row})
    summary = {
        "strict_version": STRICT_VERSION,
        "generated_at": _utc_now(),
        "suite_root": str(suite_root),
        "primary_metric": PRIMARY_METRIC,
        "search_objective": SEARCH_OBJECTIVE,
        "nmse_role": "iteration/search objective and secondary final evidence, not the primary final report metric",
        "case_count": len(case_ids),
        "arms": list(arms),
        "row_count": len(rows),
        "rows": rows,
        "iteration_trace": iteration_rows,
        "legacy_evidence_used": False,
        "greedy_stop_rule": {"min_nmse_improvement": min_improvement, "max_terms": max_terms},
        "excluded_benchmarks": ["ID_01", "experiments/06_large_pde", "experiment-08", "legacy f(x)-only corpora"],
    }
    _write_json(output_dir / "summary.json", summary)
    _write_csv(output_dir / "per_arm_formula_match.csv", rows)
    _write_markdown(output_dir / "REPORT.md", summary)
    if update_suite_summary:
        summary_path = suite_root / "summary.json"
        suite_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        suite_summary["formula_match_report"] = _display_path(output_dir / "summary.json", suite_root)
        suite_summary["formula_match_markdown_report"] = _display_path(output_dir / "REPORT.md", suite_root)
        suite_summary["final_report_primary_metric"] = PRIMARY_METRIC
        suite_summary["iteration_search_objective"] = SEARCH_OBJECTIVE
        suite_summary["nmse_role"] = summary["nmse_role"]
        _write_json(summary_path, suite_summary)
    return summary


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "case",
        "arm",
        "primary_metric",
        "support_f1",
        "support_precision",
        "support_recall",
        "missing_terms",
        "extra_terms",
        "candidate_formula",
        "train_f_nmse_secondary",
        "test_id_f_nmse_secondary",
        "test_ood_f_nmse_secondary",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(_json_safe(row[key]), sort_keys=True) if isinstance(row.get(key), list) else row.get(key) for key in fields})


def _write_markdown(path: Path, summary: Mapping[str, Any]) -> None:
    lines = [
        "# strict f(t,x) formula-match smoke report",
        "",
        f"Primary final metric: `{summary['primary_metric']}`.",
        f"Iteration/search objective: `{summary['search_objective']}`.",
        "NMSE is reported only as secondary final evidence.",
        "",
        "| case | arm | support F1 | missing terms | extra terms | secondary train f-NMSE | candidate formula |",
        "| --- | --- | ---: | --- | --- | ---: | --- |",
    ]
    for row in summary["rows"]:
        lines.append(
            "| {case} | {arm} | {f1:.3f} | {missing} | {extra} | {nmse:.3g} | `{formula}` |".format(
                case=row["case"],
                arm=row["arm"],
                f1=float(row["support_f1"]),
                missing=", ".join(row["missing_terms"]) or "-",
                extra=", ".join(row["extra_terms"]) or "-",
                nmse=float(row["train_f_nmse_secondary"]),
                formula=str(row["candidate_formula"]).replace("|", "\\|"),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, default=DEFAULT_SUITE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--max-terms", type=int, default=5)
    parser.add_argument("--ridge", type=float, default=1e-8)
    parser.add_argument("--min-improvement", type=float, default=1e-6)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--no-update-suite-summary", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_formula_match_experiment(
        args.suite_root,
        output_dir=args.output_dir,
        arms=args.arms,
        max_terms=args.max_terms,
        ridge=args.ridge,
        min_improvement=args.min_improvement,
        max_cases=args.max_cases,
        update_suite_summary=not args.no_update_suite_summary,
    )
    out_dir = Path(args.output_dir) if args.output_dir is not None else Path(args.suite_root) / DEFAULT_OUTPUT_SUBDIR
    print(
        json.dumps(
            _json_safe(
                {
                    "ok": True,
                    "summary_path": str(out_dir / "summary.json"),
                    "report_path": str(out_dir / "REPORT.md"),
                    "row_count": summary["row_count"],
                    "primary_metric": summary["primary_metric"],
                    "search_objective": summary["search_objective"],
                }
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
