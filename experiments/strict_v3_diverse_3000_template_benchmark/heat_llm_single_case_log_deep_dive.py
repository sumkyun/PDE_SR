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
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / "strict_v3_diverse_3000_template_benchmark"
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


def find_case_log_dir(run_dir: Path, case: str) -> Path:
    log_root = run_dir / "iterative_sr" / "logs" / case
    candidates = sorted(log_root.glob(f"{MODEL_ALIAS}/desc_de_*/report/final_report.json"))
    if not candidates:
        raise FileNotFoundError(f"no final_report.json for {case} under {log_root}")
    return candidates[-1].parents[1]


def analyze(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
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
    global_best = math.inf
    updates: list[int] = []
    prompt_mismatches: list[dict[str, Any]] = []
    raw_valid_counts: Counter[int] = Counter()
    raw_schema_counts: Counter[str] = Counter()
    validation_error_iters: list[dict[str, Any]] = []
    center_counter: Counter[float] = Counter()
    class_counter: Counter[str] = Counter()
    previous_min_score: float | None = None

    for item in generated["iterations"]:
        iteration = int(item["iteration"])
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
                }
            )

        best = min(candidates, key=lambda row: row["score"])
        improved = best["score"] < global_best - 1e-12
        if improved:
            global_best = best["score"]
            updates.append(iteration)
        trajectory.append(
            {
                "iteration": iteration,
                "current_min_mse": best["score"],
                "best_so_far_mse": global_best,
                "improved_global_best": improved,
                "selected_candidate_index": best["candidate_index"] + 1,
                "raw_valid_pair_count": raw.get("valid_pair_count"),
                "raw_parse_ok": raw.get("parse_ok"),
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
        )
        previous_min_score = best["score"]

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
    return trajectory, summary


def write_outputs(trajectory: list[dict[str, Any]], summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    case = summary["case"]
    (out_dir / f"{case}_trajectory.json").write_text(json.dumps(trajectory, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{case}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / f"{case}_trajectory.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(trajectory[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(trajectory)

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
        f"- raw parse failures: `{summary['raw_parse_failure_count']}`",
        f"- raw validation failures: `{summary['raw_validation_failure_count']}`",
        f"- valid pair count 분포: `{raw_valid}`",
        f"- prompt previous-MSE mismatch count: `{summary['prompt_mse_mismatch_count']}`",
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
            "- 9개 iteration은 valid pair가 3개보다 적었습니다. parse failure는 없었지만 schema/list 형태나 strict validation 문제로 effective candidate budget이 줄었습니다.",
            f"- validation error iterations: `{summary['validation_error_iters']}`",
            "",
            "## 왜 formula match가 실패했나",
            "",
            "1. **목표함수 불일치**: search는 formula identity가 아니라 f-target MSE / PDE residual류 numeric score를 줄입니다. Numeric surrogate가 낮은 MSE를 만들면 정답 심볼이 아니어도 선택됩니다.",
            "2. **heat smoothing**: forward-solve `u`에서는 f 차이가 diffusion으로 줄어듭니다. 그래서 final u-NMSE는 `1.5440e-03`인데, f 자체 NMSE는 `3.7279e-02`입니다.",
            "3. **내부 파라미터가 최적화되지 않음**: optimizer는 `params[i]` 선형 계수만 fit합니다. `x0 - 0.5`, `20`, rational center/width 같은 내부 숫자는 LLM이 찍은 값 그대로입니다.",
            "4. **center grid bias**: 후보 center가 0.50, 0.70, 0.30, 0.20 같은 round number에 몰렸습니다. 정답 두 번째 center 0.6149 근방은 충분히 세밀하게 탐색되지 않았습니다.",
            "5. **shape-diverse prompt의 부작용**: `smooth_step_combo`인데도 trig/gaussian/polynomial/rational을 계속 섞었습니다. 전체 150 candidates에서 trig 111, gaussian/exp 80, polynomial 48, rational 30이 나왔습니다.",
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
    trajectory, summary = analyze(args)
    write_outputs(trajectory, summary, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
