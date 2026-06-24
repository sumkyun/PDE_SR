#!/usr/bin/env python3
"""Deep-dive one strict_v3 heat LLM iterative-SR log.

This report is intentionally single-case: it analyzes one 50-iteration log in
detail instead of averaging across many cases.  It focuses on feedback validity,
MSE/NMSE behavior, and why numeric fit can diverge from symbolic identity.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / "03_strict_v3_diverse_3000_template_benchmark"
DEFAULT_RUN_DIR = EXPERIMENT_ROOT / "006_heat_llm_top_effect_50" / "top10_50iter_key_env"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "benchmarks" / "strict_v3_diverse_300x2" / "heat"
DEFAULT_OUTPUT_DIR = EXPERIMENT_ROOT / "007_heat_llm_single_case_log_deep_dive"
DEFAULT_CASE = "HSTRICTV3D_GSTEPSMIX_0071"
MODEL_ALIAS = "google_gemini-2.5-flash-lite"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_metric(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}e}"
    except Exception:
        return "n/a"


def fmt_delta(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):+.{digits}e}"
    except Exception:
        return "n/a"


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def display_formula(expr: str) -> str:
    text = str(expr or "")
    text = text.replace("np.", "").replace("x0", "x")
    leading_product = re.match(r"^\(([-+]?\d+(?:\.\d+)?)\)\*\(\(([-+]?\d+(?:\.\d+)?)\)\*\((.*)\)\)$", text)
    if leading_product:
        a, b, body = leading_product.groups()
        text = f"({float(a) * float(b):.2f})*({body})"
    number = re.compile(r"(?<![A-Za-z_0-9.])-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)

    def repl(match: re.Match[str]) -> str:
        if match.start() >= 2 and text[match.start() - 2 : match.start()] == "**":
            return match.group(0)
        return f"{float(match.group(0)):.2f}"

    return number.sub(repl, text)


def safe_eval(expr: str, x: np.ndarray) -> np.ndarray:
    return eval(  # noqa: S307 - constrained namespace for local generated formulas
        str(expr),
        {"__builtins__": {}},
        {
            "np": np,
            "x": x,
            "x0": x,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "tan": np.tan,
            "tanh": np.tanh,
        },
    )


def expr_from_code_params(code: str, params: list[float]) -> str:
    return_expr = ""
    for line in str(code or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("return "):
            return_expr = stripped[len("return ") :]
            break
    for idx, value in enumerate(params):
        return_expr = return_expr.replace(f"params[{idx}]", f"({float(value):.17g})")
    return return_expr


def eval_generated_code(code: str, params: list[float], x: np.ndarray) -> np.ndarray:
    local: dict[str, Any] = {}
    exec(str(code), {"np": np}, local)  # noqa: S102 - local generated function from committed experiment artifact
    return local["x0_t"](x, None, params)


def nmse(y_hat: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((y_hat - y) ** 2) / (np.var(y) + 1e-30))


def corr(y_hat: np.ndarray, y: np.ndarray) -> float:
    if float(np.std(y_hat)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(y_hat, y)[0, 1])


def term_classes(expr: str) -> list[str]:
    classes: list[str] = []
    if "tanh" in expr:
        classes.append("tanh/step")
    if "1/(" in expr or "1.0/(" in expr:
        classes.append("rational")
    if "sin" in expr or "cos" in expr:
        classes.append("trig")
    if "exp" in expr:
        classes.append("gaussian/exp")
    if re.search(r"x0\s*\*\*", expr):
        classes.append("polynomial")
    return sorted(set(classes))


def split_terms(expr: str) -> str:
    # A readable, lossy summary for table cells.
    text = expr
    text = re.sub(r"\([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?\)\*\(", "", text)
    text = text.replace(")). + ((", " ; ")
    return text[:240]


def normalize_expr(expr: str) -> str:
    return re.sub(r"\s+", "", str(expr))


def classify_iteration(row: dict[str, Any]) -> str:
    labels: list[str] = []
    if row["improved_global_best"]:
        labels.append("global_best_update")
    elif row["score_delta_vs_previous_iteration"] is not None and row["score_delta_vs_previous_iteration"] < -1e-12:
        labels.append("local_improvement_only")
    else:
        labels.append("no_improvement")
    if row["same_as_previous_selected"]:
        labels.append("exact_repeat")
    if int(row["evaluated_candidate_count"]) < 3:
        labels.append("underfilled_candidates")
    if row["validation_errors"]:
        labels.append("validation_error")
    return ",".join(labels)


def iteration_note(row: dict[str, Any]) -> str:
    bits: list[str] = []
    if row["improved_global_best"]:
        bits.append("이 시행에서 전역 best가 갱신됨.")
    elif row["score_delta_vs_previous_iteration"] is not None and row["score_delta_vs_previous_iteration"] < -1e-12:
        bits.append("직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함.")
    else:
        bits.append("직전/전역 best 대비 개선 없음.")
    if row["same_as_previous_selected"]:
        bits.append("선택식이 직전 시행과 정확히 반복됨.")
    if int(row["evaluated_candidate_count"]) < 3:
        bits.append(f"요청한 3개 중 평가 가능한 후보가 {row['evaluated_candidate_count']}개뿐이라 탐색 예산이 줄어듦.")
    if row["validation_errors"]:
        bits.append("strict validation 오류가 있어 일부 후보가 버려짐.")
    if "rational" in row["selected_classes"] and "tanh/step" in row["selected_classes"]:
        bits.append("step 정답을 직접 맞추기보다 tanh+rational surrogate로 보정하는 경향.")
    elif "tanh/step" not in row["selected_classes"]:
        bits.append("선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.")
    return " ".join(bits)


def find_case_log_dir(run_dir: Path, case: str) -> Path:
    log_root = run_dir / "iterative_sr" / "logs" / case
    candidates = sorted(log_root.glob(f"{MODEL_ALIAS}/desc_de_*/report/final_report.json"))
    if not candidates:
        raise FileNotFoundError(f"no final_report.json for {case} under {log_root}")
    return candidates[-1].parents[1]


def analyze(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    run_dir = args.run_dir.resolve()
    case = args.case
    log_dir = find_case_log_dir(run_dir, case)
    final_report = read_json(log_dir / "report" / "final_report.json")
    generated = read_json(log_dir / "report" / "generated_equations.json")
    result = read_json(run_dir / "iterative_sr" / "results" / f"{case}.json")
    symbol_rows = read_json(run_dir / "heat_llm_top_effect_50_symbol_rows.json")
    symbol_row = next(row for row in symbol_rows if row["name"] == case)
    meta = read_json(args.data_root.resolve() / "json" / f"{case}.json")

    x = np.linspace(0.0, 1.0, args.grid_size)
    y_true = safe_eval(meta["f"]["python"], x)

    trajectory: list[dict[str, Any]] = []
    candidate_details: list[dict[str, Any]] = []
    global_best = math.inf
    updates: list[int] = []
    prompt_mismatches: list[dict[str, Any]] = []
    raw_valid_counts: Counter[int] = Counter()
    raw_schema_counts: Counter[str] = Counter()
    validation_error_iters: list[dict[str, Any]] = []
    center_counter: Counter[float] = Counter()
    class_counter: Counter[str] = Counter()
    previous_min_score: float | None = None
    previous_selected_expr: str | None = None

    for item in generated["iterations"]:
        iteration = int(item["iteration"])
        previous_global_best = global_best
        raw_files = sorted((run_dir / "iterative_sr" / "raw_responses").glob(f"{case}_iter{iteration}_*.json"))
        raw = read_json(raw_files[-1]) if raw_files else {}
        raw_valid_counts[int(raw.get("valid_pair_count") or 0)] += 1
        raw_schema_counts["ode_pairs" if '"ode_pairs"' in str(raw.get("raw_content", ""))[:500] else "nonstandard"] += 1
        if raw.get("validation_errors"):
            validation_error_iters.append(
                {
                    "iteration": iteration,
                    "valid_pair_count": raw.get("valid_pair_count"),
                    "validation_errors": raw.get("validation_errors"),
                }
            )

        iter_json = read_json(log_dir / "iteration_json" / f"{case}_{iteration}.json")
        prompt_mses = [float(x) for x in re.findall(r"MSE:\s*([0-9.]+e[+-]\d+|[0-9.]+)", iter_json.get("sampler_prompt", ""))]
        prompt_prev_mse = prompt_mses[0] if prompt_mses else None
        if iteration > 1 and prompt_prev_mse is not None and previous_min_score is not None:
            if abs(prompt_prev_mse - previous_min_score) > 1e-4 * max(1.0, abs(previous_min_score)):
                prompt_mismatches.append(
                    {
                        "iteration": iteration,
                        "prompt_prev_mse": prompt_prev_mse,
                        "previous_min_score": previous_min_score,
                    }
                )

        raw_candidate_count = len(iter_json.get("raw_candidates") or [])
        evaluated_candidate_count = len(iter_json.get("evaluated_candidates") or item["candidates"])
        candidates: list[dict[str, Any]] = []
        for candidate in item["candidates"]:
            score = float(candidate["dim_scores"]["x0_t"])
            params = [float(v) for v in candidate["params"]["x0_t"]]
            code = candidate["equations"]["x0_t"]
            proposal_expr = expr_from_code_params(code, params)
            try:
                y_pred = eval_generated_code(code, params, x)
                f_mse = float(np.mean((y_pred - y_true) ** 2))
                f_nmse = nmse(y_pred, y_true)
                f_corr = corr(y_pred, y_true)
            except Exception:
                f_mse = float("nan")
                f_nmse = float("nan")
                f_corr = float("nan")
            classes = term_classes(proposal_expr)
            for cls in classes:
                class_counter[cls] += 1
            for match in re.finditer(r"x0\s*-\s*([0-9.]+)", proposal_expr):
                try:
                    center_counter[round(float(match.group(1)), 2)] += 1
                except Exception:
                    pass
            candidate_row = {
                "iteration": iteration,
                "candidate_index": int(candidate["candidate_index"]) + 1,
                "score_x0_t": score,
                "score_x1_t": float(candidate["dim_scores"].get("x1_t", float("nan"))),
                "proposal_expr": proposal_expr,
                "display_proposal_expr": display_formula(proposal_expr),
                "reasoning": candidate.get("reasoning", ""),
                "f_mse_vs_true": f_mse,
                "f_nmse_vs_true": f_nmse,
                "f_corr_vs_true": f_corr,
                "classes": classes,
                "x0_params": params,
                "x1_params": [float(v) for v in candidate["params"].get("x1_t", [])],
                "optimization_method_x0_t": candidate.get("optimization_methods", {}).get("x0_t"),
                "raw_valid_pair_count": raw.get("valid_pair_count"),
                "raw_parse_ok": raw.get("parse_ok"),
                "raw_candidate_count": raw_candidate_count,
                "evaluated_candidate_count": evaluated_candidate_count,
                "validation_errors": raw.get("validation_errors") or [],
                "prompt_previous_mse": prompt_prev_mse,
                "previous_iteration_selected_mse": previous_min_score,
                "previous_global_best_before_iteration": None if math.isinf(previous_global_best) else previous_global_best,
            }
            candidates.append(
                {
                    "candidate_index": int(candidate["candidate_index"]),
                    "score": score,
                    "proposal_expr": proposal_expr,
                    "reasoning": candidate.get("reasoning", ""),
                    "f_mse": f_mse,
                    "f_nmse": f_nmse,
                    "f_corr": f_corr,
                    "classes": classes,
                    "detail_row": candidate_row,
                }
            )

        best = min(candidates, key=lambda row: row["score"])
        improved = best["score"] < global_best - 1e-12
        if improved:
            global_best = best["score"]
            updates.append(iteration)
        same_as_previous = (
            previous_selected_expr is not None and normalize_expr(previous_selected_expr) == normalize_expr(best["proposal_expr"])
        )
        score_delta_vs_previous_iteration = None if previous_min_score is None else best["score"] - previous_min_score
        score_delta_vs_previous_global_best = (
            None if math.isinf(previous_global_best) else best["score"] - previous_global_best
        )
        trajectory_row = {
            "iteration": iteration,
            "current_min_mse": best["score"],
            "best_so_far_mse": global_best,
            "previous_iteration_selected_mse": previous_min_score,
            "previous_global_best_before_iteration": None if math.isinf(previous_global_best) else previous_global_best,
            "score_delta_vs_previous_iteration": score_delta_vs_previous_iteration,
            "score_delta_vs_previous_global_best": score_delta_vs_previous_global_best,
            "improved_global_best": improved,
            "same_as_previous_selected": same_as_previous,
            "selected_candidate_index": best["candidate_index"] + 1,
            "raw_valid_pair_count": raw.get("valid_pair_count"),
            "raw_parse_ok": raw.get("parse_ok"),
            "raw_candidate_count": raw_candidate_count,
            "evaluated_candidate_count": evaluated_candidate_count,
            "validation_errors": raw.get("validation_errors") or [],
            "prompt_previous_mse": prompt_prev_mse,
            "selected_f_mse_vs_true": best["f_mse"],
            "selected_f_nmse_vs_true": best["f_nmse"],
            "selected_f_corr_vs_true": best["f_corr"],
            "selected_classes": ",".join(best["classes"]),
            "selected_reasoning": best["reasoning"],
            "selected_proposal_expr": best["proposal_expr"],
            "candidate_scores": [row["score"] for row in candidates],
        }
        trajectory_row["diagnostic_labels"] = classify_iteration(trajectory_row)
        trajectory_row["diagnostic_note"] = iteration_note(trajectory_row)
        trajectory.append(trajectory_row)
        for candidate in candidates:
            detail = candidate["detail_row"]
            detail["selected_by_iteration"] = candidate is best
            detail["iteration_best_score"] = best["score"]
            detail["global_best_after_iteration"] = global_best
            detail["improved_global_best"] = improved and candidate is best
            detail["score_delta_vs_iteration_best"] = candidate["score"] - best["score"]
            detail["score_delta_vs_previous_iteration"] = (
                None if previous_min_score is None else candidate["score"] - previous_min_score
            )
            detail["score_delta_vs_previous_global_best"] = (
                None if math.isinf(previous_global_best) else candidate["score"] - previous_global_best
            )
            candidate_details.append(detail)
        previous_min_score = best["score"]
        previous_selected_expr = best["proposal_expr"]

    final_code = final_report["best_code_per_dim"]["x0_t"]
    final_params = [float(v) for v in final_report["best_params_per_dim"]["x0_t"]]
    final_expr = expr_from_code_params(final_code, final_params)
    y_final = safe_eval(final_expr, x)
    c_tanh = -10.612731712632106 * np.tanh(20 * (x - 0.5))
    c_sin = -0.01257609621014169 * np.sin(4 * np.pi * x)
    c_rational = -12.085196877390118 / (1 + 10 * (x - 0.2) ** 2)
    true_stats = {
        "mean": float(np.mean(y_true)),
        "std": float(np.std(y_true)),
        "var": float(np.var(y_true)),
        "min": float(np.min(y_true)),
        "max": float(np.max(y_true)),
    }
    component_checks = {
        "final_full": {
            "mse": float(np.mean((y_final - y_true) ** 2)),
            "nmse": nmse(y_final, y_true),
            "corr": corr(y_final, y_true),
            "max_abs_error": float(np.max(np.abs(y_final - y_true))),
        },
        "tanh_only": {
            "mse": float(np.mean((c_tanh - y_true) ** 2)),
            "nmse": nmse(c_tanh, y_true),
            "corr": corr(c_tanh, y_true),
        },
        "tanh_plus_rational": {
            "mse": float(np.mean((c_tanh + c_rational - y_true) ** 2)),
            "nmse": nmse(c_tanh + c_rational, y_true),
            "corr": corr(c_tanh + c_rational, y_true),
        },
        "tanh_plus_sin": {
            "mse": float(np.mean((c_tanh + c_sin - y_true) ** 2)),
            "nmse": nmse(c_tanh + c_sin, y_true),
            "corr": corr(c_tanh + c_sin, y_true),
        },
    }

    no_improve_windows: list[tuple[int, int, int]] = []
    last_update = 0
    for iteration in updates:
        if iteration - last_update - 1 > 0:
            no_improve_windows.append((last_update + 1, iteration - 1, iteration - last_update - 1))
        last_update = iteration
    if final_report["evolution_num"] - last_update > 0:
        no_improve_windows.append((last_update + 1, final_report["evolution_num"], final_report["evolution_num"] - last_update))

    summary = {
        "case": case,
        "run_dir": str(run_dir),
        "log_dir": str(log_dir),
        "result_path": str(run_dir / "iterative_sr" / "results" / f"{case}.json"),
        "final_report_path": str(log_dir / "report" / "final_report.json"),
        "generated_equations_path": str(log_dir / "report" / "generated_equations.json"),
        "true_f_expr": meta["f"]["python"],
        "display_true_f_expr": display_formula(meta["f"]["python"]),
        "final_proposal_expr": final_expr,
        "display_final_proposal_expr": display_formula(final_expr),
        "true_step_params": meta["generation"]["candidate_metadata"]["metadata"]["numeric_params"]["steps"],
        "symbol_status": symbol_row["status"],
        "matched_atoms": symbol_row["matched_atoms"],
        "missing_atoms": symbol_row["missing_atoms"],
        "extra_proposal_atoms": symbol_row["extra_proposal_atoms"],
        "raw_response_count": result.get("raw_response_count"),
        "intended_candidate_slot_count": final_report["evolution_num"] * 3,
        "evaluated_candidate_count": len(candidate_details),
        "lost_candidate_slot_count": final_report["evolution_num"] * 3 - len(candidate_details),
        "raw_parse_failure_count": result.get("raw_parse_failure_count"),
        "raw_validation_failure_count": result.get("raw_validation_failure_count"),
        "raw_valid_pair_counts": dict(sorted(raw_valid_counts.items())),
        "raw_schema_counts": dict(sorted(raw_schema_counts.items())),
        "validation_error_iters": validation_error_iters,
        "prompt_mse_mismatch_count": len(prompt_mismatches),
        "prompt_mse_mismatches": prompt_mismatches,
        "best_iteration": final_report["best_iteration"],
        "best_mse_x0_t": final_report["best_scores_per_dim"]["x0_t"],
        "nmse_ood_forward": final_report["nmse_ood"],
        "nmse_final_t_forward": final_report["nmse_final_t"],
        "updates": updates,
        "no_improve_windows": no_improve_windows,
        "class_counter_all_candidates": dict(class_counter.most_common()),
        "top_centers_all_candidates": [(center, count) for center, count in center_counter.most_common(15)],
        "true_stats": true_stats,
        "component_checks": component_checks,
    }
    return trajectory, summary, candidate_details


def csv_ready(row: dict[str, Any]) -> dict[str, Any]:
    ready: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, (list, dict, tuple)):
            ready[key] = compact_json(value)
        else:
            ready[key] = value
    return ready


def write_full_iteration_detail_md(
    trajectory: list[dict[str, Any]], candidate_details: list[dict[str, Any]], summary: dict[str, Any], out_dir: Path
) -> None:
    case = summary["case"]
    by_iter: dict[int, list[dict[str, Any]]] = {}
    for row in candidate_details:
        by_iter.setdefault(int(row["iteration"]), []).append(row)
    md: list[str] = [
        f"# 007-DETAIL 50회 LLM 시행 로그 전체 분석 — {case}",
        "",
        "이 파일은 요약이 아니라, 50번의 LLM iterative-SR 시행 로그를 iteration 단위로 전부 펼친 분석입니다.",
        "각 시행마다 prompt에 들어간 직전 MSE, raw response 유효 후보 수, validation 오류, 평가된 후보별 MSE/NMSE/corr, 선택된 수식을 함께 기록했습니다.",
        "",
        "## 읽는 법",
        "",
        "- `prompt prev MSE`: 해당 iteration prompt에 feedback으로 들어간 직전 선택 후보의 MSE입니다. iteration 1은 이전 후보가 없어서 `n/a`입니다.",
        "- `current min MSE`: 그 iteration에서 평가된 후보들 중 가장 낮은 `x0_t` score입니다.",
        "- `best-so-far MSE`: 1회부터 현재까지의 전역 최저 MSE입니다.",
        "- `Δ prev iter`: 직전 iteration 선택 후보 대비 MSE 변화입니다. 음수면 직전 시행보다 좋아진 것입니다.",
        "- `Δ prev best`: 직전 전역 best 대비 MSE 변화입니다. 음수면 전역 best 갱신입니다.",
        "- `f NMSE/corr`: 정답 f 식과 후보 f 식을 같은 x grid에서 직접 비교한 값입니다. forward PDE의 u-NMSE가 아닙니다.",
        "- 함수식 내부 숫자는 사람이 읽기 쉽도록 소수 둘째 자리까지 표시했습니다.",
        "",
        "## 전체 로그 수량 체크",
        "",
        f"- raw response 로그: `{summary['raw_response_count']}`개",
        f"- iteration JSON 로그: `{len(trajectory)}`개",
        f"- 의도한 후보 slot: `{summary['intended_candidate_slot_count']}`개 (= 50회 × 3개)",
        f"- 실제 평가된 후보: `{summary['evaluated_candidate_count']}`개",
        f"- 줄어든 후보 slot: `{summary['lost_candidate_slot_count']}`개",
        f"- valid pair count 분포: `{summary['raw_valid_pair_counts']}`",
        f"- parse 실패: `{summary['raw_parse_failure_count']}`개",
        f"- validation 실패가 있었던 raw response: `{summary['raw_validation_failure_count']}`개",
        f"- feedback MSE 불일치: `{summary['prompt_mse_mismatch_count']}`개",
        "",
        "핵심: 로그는 50회 전부 남아 있고 feedback 숫자는 맞았습니다. 문제는 50회 중 44회가 전역 best를 못 갱신했고, 9회는 평가 가능한 후보가 3개보다 적었으며, 탐색이 정답의 두 logistic step 대신 round-number tanh/rational/trig surrogate로 흘렀다는 점입니다.",
        "",
        "## 50회 한 줄 요약",
        "",
        "| iter | label | raw valid/eval | prompt prev MSE | current min MSE | best-so-far MSE | Δ prev iter | Δ prev best | selected | f NMSE | f corr |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in trajectory:
        md.append(
            f"| {row['iteration']} | `{row['diagnostic_labels']}` | {row['raw_valid_pair_count']}/{row['evaluated_candidate_count']} | "
            f"{fmt_metric(row['prompt_previous_mse'])} | {fmt_metric(row['current_min_mse'])} | {fmt_metric(row['best_so_far_mse'])} | "
            f"{fmt_delta(row['score_delta_vs_previous_iteration'])} | {fmt_delta(row['score_delta_vs_previous_global_best'])} | "
            f"{row['selected_candidate_index']} | {fmt_metric(row['selected_f_nmse_vs_true'])} | {fmt_metric(row['selected_f_corr_vs_true'])} |"
        )

    md.extend(
        [
            "",
            "## Iteration별 후보 상세",
            "",
        ]
    )
    for row in trajectory:
        iteration = int(row["iteration"])
        md.extend(
            [
                f"### Iteration {iteration:02d} — `{row['diagnostic_labels']}`",
                "",
                f"- feedback: prompt prev MSE `{fmt_metric(row['prompt_previous_mse'])}`, 직전 선택 MSE `{fmt_metric(row['previous_iteration_selected_mse'])}`",
                f"- raw/eval: parse_ok `{row['raw_parse_ok']}`, valid_pair_count `{row['raw_valid_pair_count']}`, raw candidates `{row['raw_candidate_count']}`, evaluated `{row['evaluated_candidate_count']}`",
                f"- selected: candidate `{row['selected_candidate_index']}`, current min MSE `{fmt_metric(row['current_min_mse'])}`, best-so-far `{fmt_metric(row['best_so_far_mse'])}`",
                f"- selected f 직접 비교: MSE `{fmt_metric(row['selected_f_mse_vs_true'])}`, NMSE `{fmt_metric(row['selected_f_nmse_vs_true'])}`, corr `{fmt_metric(row['selected_f_corr_vs_true'])}`",
                f"- note: {row['diagnostic_note']}",
            ]
        )
        if row["validation_errors"]:
            md.append(f"- validation errors: `{row['validation_errors']}`")
        md.extend(
            [
                "",
                "| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |",
                "| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
            ]
        )
        for cand in sorted(by_iter[iteration], key=lambda item: int(item["candidate_index"])):
            selected = "Y" if cand["selected_by_iteration"] else ""
            classes = ",".join(cand["classes"]) if cand["classes"] else "-"
            md.append(
                f"| {cand['candidate_index']} | {selected} | {fmt_metric(cand['score_x0_t'])} | "
                f"{fmt_delta(cand['score_delta_vs_iteration_best'])} | {fmt_delta(cand['score_delta_vs_previous_iteration'])} | "
                f"{fmt_metric(cand['f_nmse_vs_true'])} | {fmt_metric(cand['f_corr_vs_true'])} | {classes} | "
                f"`{cand['display_proposal_expr'][:220]}` | {str(cand['reasoning'])[:180]} |"
            )
        md.append("")

    md.extend(
        [
            "## 이 50회 로그에서 직접 보이는 실패 패턴",
            "",
            "1. **feedback 숫자 오류는 아님** — iteration 2-50에서 prompt prev MSE와 직전 선택 MSE 불일치가 0개입니다.",
            "2. **탐색 예산 손실이 있음** — 150개 slot 중 134개만 평가됐습니다. 16개 slot이 schema/validation/중복 key/raw 형식 문제 등으로 사라졌습니다.",
            "3. **개선은 6회뿐** — 전역 best 갱신은 1, 2, 7, 20, 21, 49회뿐입니다. 특히 22-48은 27회 연속 정체입니다.",
            "4. **수식 심볼은 계속 빗나감** — 정답은 logistic step 2개인데, 반복적으로 gaussian/trig/polynomial/rational이 섞입니다.",
            "5. **최종 best도 정답 심볼이 아님** — iteration 49/50은 tanh + 거의 0인 sin + rational입니다. rational이 두 번째 logistic step을 직접 맞춘 게 아니라 전체 곡률을 보정합니다.",
            "",
            "## 산출물",
            "",
            f"- 이 상세 MD: `007_HEAT_LLM_SINGLE_CASE_50_ITERATION_DETAILS_{case}.md`",
            f"- 후보별 상세 CSV: `{case}_candidate_details.csv`",
            f"- 후보별 상세 JSON: `{case}_candidate_details.json`",
            f"- iteration 요약 CSV/JSON: `{case}_trajectory.csv`, `{case}_trajectory.json`",
            f"- 요약 JSON: `{case}_summary.json`",
        ]
    )
    (out_dir / f"007_HEAT_LLM_SINGLE_CASE_50_ITERATION_DETAILS_{case}.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )


def write_outputs(
    trajectory: list[dict[str, Any]], summary: dict[str, Any], candidate_details: list[dict[str, Any]], out_dir: Path
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    case = summary["case"]
    (out_dir / f"{case}_trajectory.json").write_text(json.dumps(trajectory, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{case}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{case}_candidate_details.json").write_text(
        json.dumps(candidate_details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / f"{case}_trajectory.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(trajectory[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_ready(row) for row in trajectory)
    with (out_dir / f"{case}_candidate_details.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(candidate_details[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_ready(row) for row in candidate_details)
    write_full_iteration_detail_md(trajectory, candidate_details, summary, out_dir)

    improvements = [row for row in trajectory if row["improved_global_best"]]
    best_rows = sorted(trajectory, key=lambda row: row["current_min_mse"])[:12]
    raw_valid = summary["raw_valid_pair_counts"]
    comp = summary["component_checks"]
    md: list[str] = [
        f"# 007 Single-case LLM log deep dive — {case}",
        "",
        "이 문서는 여러 케이스 평균이 아니라 한 케이스의 50회 LLM iterative-SR 로그를 깊게 본 결과입니다.",
        "대상은 `HSTRICTV3D_GSTEPSMIX_0071` 하나입니다.",
        "",
        "## 결론 먼저",
        "",
        "원인은 API/key 실패나 로그 feedback 숫자 오류가 아닙니다. 이 케이스에서는 feedback MSE가 실제 직전 선택 후보 MSE와 모두 일치했습니다.",
        "실패의 핵심은 `feedback이 너무 약하고`, `heat PDE forward solve가 f 차이를 강하게 smoothing하며`, `LLM search가 center/sharpness 같은 내부 symbolic parameter를 연속 최적화하지 못한다`는 점입니다.",
        "그래서 PDE 출력 `u` 기준 NMSE는 낮지만, f 수식의 두 번째 step 심볼/파라미터는 못 맞췄습니다.",
        "",
        "## 대상 케이스와 정답/제안",
        "",
        f"- case: `{case}`",
        "- family: `smooth_step_combo` / token `GSTEPSMIX`",
        f"- 정답 f: `{summary['display_true_f_expr']}`",
        f"- LLM best f: `{summary['display_final_proposal_expr']}`",
        f"- symbol status: `{summary['symbol_status']}`",
        f"- matched atoms: `{summary['matched_atoms']}`",
        f"- missing atoms: `{summary['missing_atoms']}`",
        f"- extra proposal atoms: `{summary['extra_proposal_atoms']}`",
        "",
        "해석: 정답은 가까운 위치의 hard logistic step 두 개입니다. 첫 step은 대략 맞췄지만, 두 번째 step은 explicit step으로 못 찾고 broad rational term으로 수치 보정했습니다.",
        "",
        "## NMSE/MSE가 실제로 어땠나",
        "",
        f"- final report best iteration: `{summary['best_iteration']}` / `50`",
        f"- f-target MSE score `x0_t`: `{fmt_metric(summary['best_mse_x0_t'])}`",
        f"- forward-solve OOD NMSE, whole grid: `{fmt_metric(summary['nmse_ood_forward'])}`",
        f"- forward-solve OOD NMSE, final t: `{fmt_metric(summary['nmse_final_t_forward'])}`",
        f"- 직접 계산한 final f-vs-true MSE: `{fmt_metric(comp['final_full']['mse'])}`",
        f"- 직접 계산한 final f-vs-true NMSE: `{fmt_metric(comp['final_full']['nmse'])}`",
        f"- 직접 계산한 final f-vs-true corr: `{fmt_metric(comp['final_full']['corr'])}`",
        f"- 직접 계산한 max |f_hat - f_true|: `{fmt_metric(comp['final_full']['max_abs_error'])}`",
        "",
        "중요: `u` 기준 OOD NMSE `1.5440e-03`은 좋아 보이지만, f 자체 NMSE는 `3.7279e-02`입니다. heat equation의 smoothing 때문에 f의 구조적 오차가 u에서는 더 작게 보입니다.",
        "",
        "## 50회 trajectory 요약",
        "",
        f"- global best가 갱신된 iteration: `{summary['updates']}`",
        f"- 개선 횟수: `{len(summary['updates'])}` / `50`",
        f"- 개선 없는 긴 구간: `{summary['no_improve_windows']}`",
        f"- raw response count: `{summary['raw_response_count']}`",
        f"- intended candidate slots: `{summary['intended_candidate_slot_count']}` (= 50회 × 3개)",
        f"- evaluated candidates: `{summary['evaluated_candidate_count']}`",
        f"- lost candidate slots: `{summary['lost_candidate_slot_count']}`",
        f"- raw parse failures: `{summary['raw_parse_failure_count']}`",
        f"- raw validation failures: `{summary['raw_validation_failure_count']}`",
        f"- valid pair count 분포: `{raw_valid}`",
        f"- prompt previous-MSE mismatch count: `{summary['prompt_mse_mismatch_count']}`",
        f"- 50회 전체 상세 로그 분석: `007_HEAT_LLM_SINGLE_CASE_50_ITERATION_DETAILS_{case}.md`",
        "",
        "| iter | current min MSE | best-so-far MSE | selected classes | f NMSE vs true | f corr vs true | proposal summary |",
        "| ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for row in trajectory:
        if row["improved_global_best"] or row["iteration"] in {1, 2, 7, 20, 21, 30, 40, 45, 46, 47, 48, 49, 50}:
            md.append(
                f"| {row['iteration']} | {fmt_metric(row['current_min_mse'])} | {fmt_metric(row['best_so_far_mse'])} | "
                f"{row['selected_classes'] or '-'} | {fmt_metric(row['selected_f_nmse_vs_true'])} | "
                f"{fmt_metric(row['selected_f_corr_vs_true'])} | `{display_formula(row['selected_proposal_expr'])[:180]}` |"
            )
    md.extend(
        [
            "",
            "## Top-MSE 후보들",
            "",
            "| rank | iter | MSE | f NMSE | f corr | selected classes | proposal summary |",
            "| ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for rank, row in enumerate(best_rows, start=1):
        md.append(
            f"| {rank} | {row['iteration']} | {fmt_metric(row['current_min_mse'])} | "
            f"{fmt_metric(row['selected_f_nmse_vs_true'])} | {fmt_metric(row['selected_f_corr_vs_true'])} | "
            f"{row['selected_classes'] or '-'} | `{display_formula(row['selected_proposal_expr'])[:180]}` |"
        )
    md.extend(
        [
            "",
            "## Feedback 유효성 판단",
            "",
            "- 숫자 자체는 유효했습니다. iteration 2-50의 prompt 안 `[Previous Attempt ... MSE]`가 직전 iteration의 selected MSE와 모두 일치했습니다.",
            "- 하지만 feedback 내용은 scalar MSE 하나와 직전 수식뿐입니다. residual이 x의 어디에서 틀렸는지, center를 어느 방향으로 옮겨야 하는지, 두 step이 필요하다는 구조 정보는 없습니다.",
            "- 특히 iteration 22-48은 27회 연속으로 global best를 못 갱신했습니다. 마지막 best는 긴 정체 뒤 iteration 49에서 우연히 더 좋은 surrogate가 나온 형태입니다.",
            "- 9개 iteration은 valid pair가 3개보다 적었습니다. parse failure는 없었지만 schema/list 형태나 strict validation 문제로 effective candidate budget이 150 slot에서 134 evaluated candidates로 줄었습니다.",
            f"- validation error iterations: `{summary['validation_error_iters']}`",
            "",
            "## 왜 formula match가 실패했나",
            "",
            "1. **목표함수 불일치**: search는 formula identity가 아니라 f-target MSE / PDE residual류 numeric score를 줄입니다. Numeric surrogate가 낮은 MSE를 만들면 정답 심볼이 아니어도 선택됩니다.",
            "2. **heat smoothing**: forward-solve `u`에서는 f 차이가 diffusion으로 줄어듭니다. 그래서 final u-NMSE는 `1.5440e-03`인데, f 자체 NMSE는 `3.7279e-02`입니다.",
            "3. **내부 파라미터가 최적화되지 않음**: optimizer는 `params[i]` 선형 계수만 fit합니다. `x0 - 0.5`, `20`, rational center/width 같은 내부 숫자는 LLM이 찍은 값 그대로입니다.",
            "4. **center grid bias**: 후보 center가 0.50, 0.70, 0.30, 0.20 같은 round number에 몰렸습니다. 정답 두 번째 center 0.6149 근방은 충분히 세밀하게 탐색되지 않았습니다.",
            "5. **shape-diverse prompt의 부작용**: `smooth_step_combo`인데도 trig/gaussian/polynomial/rational을 계속 섞었습니다. 평가된 134개 후보에서 trig 111, gaussian/exp 80, polynomial 48, rational 30 label이 나왔습니다.",
            "6. **두 step의 식별 난이도**: 정답 두 step은 center가 0.5246과 0.6149로 가깝고, 두 번째 step은 첫 step보다 작고 반대 부호입니다. 한 개 tanh + broad rational로도 f shape/corr이 꽤 맞아버립니다.",
            "",
            "## Component check: final surrogate가 어떻게 속였나",
            "",
            f"- tanh only f-NMSE: `{fmt_metric(comp['tanh_only']['nmse'])}`, corr `{fmt_metric(comp['tanh_only']['corr'])}`",
            f"- tanh + rational f-NMSE: `{fmt_metric(comp['tanh_plus_rational']['nmse'])}`, corr `{fmt_metric(comp['tanh_plus_rational']['corr'])}`",
            f"- tanh + sin f-NMSE: `{fmt_metric(comp['tanh_plus_sin']['nmse'])}`, corr `{fmt_metric(comp['tanh_plus_sin']['corr'])}`",
            "",
            "즉 final 성능은 거의 `tanh + rational`이 만든 것입니다. sin 계수는 거의 0이라 구조적으로 의미가 작습니다. rational term은 두 번째 logistic step을 맞춘 게 아니라, 전체 offset/curvature를 넓게 보정하는 surrogate입니다.",
            "",
            "## 다음 실험 가설",
            "",
            "- smooth_step_combo family에서는 candidate grammar를 `two logistic/sigmoid/tanh steps`로 제한하는 ablation을 돌려야 합니다.",
            "- LLM이 center/sharpness를 찍고 끝내지 말고, center/sharpness까지 nonlinear optimize하거나 grid-refine해야 합니다.",
            "- feedback에는 scalar MSE만 주지 말고 residual peak 위치, derivative peak 위치, best-so-far 구조, rejected low-score structures를 같이 줘야 합니다.",
            "- scoring에 formula-prior penalty를 넣어야 합니다: smooth_step_combo 케이스에서 trig/rational/gaussian extra atoms를 낮은 우선순위로 두거나 sparsity/grammar penalty를 부여해야 합니다.",
            "- forward `u` NMSE와 f-symbol match를 분리 보고해야 합니다. 이 케이스처럼 `u` NMSE가 좋아도 formula match는 실패할 수 있습니다.",
            "",
            "## Evidence files",
            "",
            f"- final report: `{summary['final_report_path']}`",
            f"- generated equations: `{summary['generated_equations_path']}`",
            f"- result JSON: `{summary['result_path']}`",
            f"- trajectory CSV: `{case}_trajectory.csv`",
            f"- trajectory JSON: `{case}_trajectory.json`",
            f"- full 50-iteration detail MD: `007_HEAT_LLM_SINGLE_CASE_50_ITERATION_DETAILS_{case}.md`",
            f"- candidate detail CSV: `{case}_candidate_details.csv`",
            f"- candidate detail JSON: `{case}_candidate_details.json`",
            f"- summary JSON: `{case}_summary.json`",
        ]
    )
    (out_dir / f"007_HEAT_LLM_SINGLE_CASE_LOG_DEEP_DIVE_{case}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default=DEFAULT_CASE)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--grid-size", type=int, default=1001)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    trajectory, summary, candidate_details = analyze(args)
    write_outputs(trajectory, summary, candidate_details, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
