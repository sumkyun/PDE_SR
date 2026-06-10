#!/usr/bin/env python3
"""Summarize strict_v3 top-effect heat LLM 50-evolution results.

The report intentionally emphasizes symbolic/parameter agreement instead of
NMSE/correlation.  Numeric fit metrics from the final report are retained only
as supplementary diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.strict_v3_diverse_3000_template_benchmark.heat_symbol_parameter_match import (  # noqa: E402
    atom_to_json,
    compact_atom,
    greedy_match,
    parse_atoms,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / "strict_v3_diverse_3000_template_benchmark"
DEFAULT_OUTPUT_DIR = EXPERIMENT_ROOT / "006_heat_llm_top_effect_50"
DEFAULT_CASE_ROWS = (
    EXPERIMENT_ROOT
    / "004_heat_counterfactual_visual_compare"
    / "heat_counterfactual_visual_compare_rows.json"
)
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "benchmarks" / "strict_v3_diverse_300x2" / "heat"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_metric(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}e}"
    except Exception:
        return "n/a"


def fmt_formula_number(value: float) -> str:
    return f"{float(value):.2f}"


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
        return fmt_formula_number(float(match.group(0)))

    return number.sub(repl, text)


def extract_return_expr(code: str) -> str:
    for line in str(code or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("return "):
            return stripped[len("return ") :].strip()
    return ""


def substitute_params(expr: str, params: list[float]) -> str:
    out = str(expr or "")
    for idx, value in enumerate(params):
        out = out.replace(f"params[{idx}]", f"({float(value):.12g})")
    return out


def latest_run_dir(output_dir: Path) -> Path:
    candidates = [p for p in output_dir.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"no run dirs under {output_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime_ns)


def final_reports(run_dir: Path) -> dict[str, Path]:
    logs_dir = run_dir / "iterative_sr" / "logs"
    reports: dict[str, Path] = {}
    for path in sorted(logs_dir.glob("*/google_gemini-2.5-flash-lite/*/report/final_report.json")):
        try:
            problem = str(read_json(path).get("problem_name") or path.parts[-5])
        except Exception:
            problem = path.parts[-5]
        existing = reports.get(problem)
        if existing is None or path.stat().st_mtime_ns > existing.stat().st_mtime_ns:
            reports[problem] = path
    return reports


def case_order(rows_path: Path) -> dict[str, dict[str, Any]]:
    rows = read_json(rows_path)
    return {str(row["name"]): row for row in rows}


def row_from_report(problem: str, report_path: Path, data_root: Path, case_meta: dict[str, Any] | None) -> dict[str, Any]:
    report = read_json(report_path)
    meta = read_json(data_root / "json" / f"{problem}.json")
    generation = meta.get("generation") or {}
    true_expr = str((meta.get("f") or meta.get("forcing_term") or {}).get("python", ""))
    best_code = str((report.get("best_code_per_dim") or {}).get("x0_t") or "")
    best_params = [float(x) for x in ((report.get("best_params_per_dim") or {}).get("x0_t") or [])]
    return_expr = extract_return_expr(best_code)
    proposal_expr = substitute_params(return_expr, best_params)

    true_atoms = parse_atoms(true_expr)
    pred_atoms = parse_atoms(proposal_expr)
    matched, missing, extra = greedy_match(true_atoms, pred_atoms)
    true_classes = {atom.cls for atom in true_atoms}
    pred_classes = {atom.cls for atom in pred_atoms}
    matched_classes = {atom.cls for atom, _ in matched}
    missing_classes = sorted(true_classes - pred_classes)
    extra_classes = sorted(pred_classes - true_classes)

    atom_recall = 1.0 if not true_atoms else len(matched) / len(true_atoms)
    symbol_class_recall = 1.0 if not true_classes else len(true_classes & pred_classes) / len(true_classes)
    all_symbol_classes_present = not missing_classes
    all_parameters_matched = not missing
    clean_exactish = all_parameters_matched and not extra
    if clean_exactish:
        status = "clean_symbol_and_parameter_match"
    elif all_parameters_matched:
        status = "true_params_match_with_extra_atoms"
    elif all_symbol_classes_present:
        status = "symbols_present_params_miss"
    elif atom_recall >= 0.5:
        status = "partial_parameter_match"
    else:
        status = "symbol_or_parameter_miss"

    return {
        "selection_rank": int((case_meta or {}).get("selection_rank") or 999999),
        "name": problem,
        "family": generation.get("candidate_family"),
        "case_token": ((generation.get("diversity") or {}).get("case_token")),
        "status": status,
        "evolution_num": int(report.get("evolution_num") or 0),
        "best_iteration": report.get("best_iteration"),
        "best_x0_score": (report.get("best_scores_per_dim") or {}).get("x0_t"),
        "nmse_ood_supplement": report.get("nmse_ood"),
        "nmse_final_t_supplement": report.get("nmse_final_t"),
        "true_atom_count": len(true_atoms),
        "matched_atom_count": len(matched),
        "missing_atom_count": len(missing),
        "proposal_atom_count": len(pred_atoms),
        "extra_proposal_atom_count": len(extra),
        "atom_parameter_recall": atom_recall,
        "symbol_class_recall": symbol_class_recall,
        "all_symbol_classes_present": all_symbol_classes_present,
        "all_parameters_matched": all_parameters_matched,
        "clean_exactish_match": clean_exactish,
        "true_symbol_classes": ",".join(sorted(true_classes)),
        "proposal_symbol_classes": ",".join(sorted(pred_classes)),
        "matched_symbol_classes": ",".join(sorted(matched_classes)),
        "missing_symbol_classes": ",".join(missing_classes),
        "extra_symbol_classes": ",".join(extra_classes),
        "missing_atoms": " ; ".join(compact_atom(atom) for atom in missing),
        "extra_proposal_atoms": " ; ".join(compact_atom(atom) for atom in extra),
        "matched_atoms": " ; ".join(f"{compact_atom(t)} -> {compact_atom(p)}" for t, p in matched),
        "true_atoms_json": json.dumps([atom_to_json(atom) for atom in true_atoms], ensure_ascii=False),
        "proposal_atoms_json": json.dumps([atom_to_json(atom) for atom in pred_atoms], ensure_ascii=False),
        "true_f_expr": true_expr,
        "proposal_expr": proposal_expr,
        "display_true_f_expr": display_formula(true_expr),
        "display_proposal_expr": display_formula(proposal_expr),
        "best_code_x0_t": best_code,
        "best_params_x0_t": json.dumps(best_params, ensure_ascii=False),
        "report_path": str(report_path),
    }


def summarize(rows: list[dict[str, Any]], run_dir: Path) -> dict[str, Any]:
    status_counts = Counter(row["status"] for row in rows)
    by_family: dict[str, Counter[str]] = defaultdict(Counter)
    by_atom_class: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        by_family[str(row.get("family") or "")][row["status"]] += 1
        for atom in json.loads(row["true_atoms_json"]):
            by_atom_class[atom["class"]]["true"] += 1
        for pair in row["matched_atoms"].split(" ; "):
            if " -> " in pair:
                by_atom_class[pair.split("(", 1)[0]]["matched"] += 1
    return {
        "run_dir": str(run_dir),
        "rows": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "all_symbol_classes_present": sum(1 for row in rows if row["all_symbol_classes_present"]),
        "all_parameters_matched": sum(1 for row in rows if row["all_parameters_matched"]),
        "clean_exactish_match": sum(1 for row in rows if row["clean_exactish_match"]),
        "atom_parameter_recall_eq_1": sum(1 for row in rows if float(row["atom_parameter_recall"]) >= 0.999),
        "atom_parameter_recall_ge_0_5": sum(1 for row in rows if float(row["atom_parameter_recall"]) >= 0.5),
        "symbol_class_recall_eq_1": sum(1 for row in rows if float(row["symbol_class_recall"]) >= 0.999),
        "symbol_class_recall_ge_0_5": sum(1 for row in rows if float(row["symbol_class_recall"]) >= 0.5),
        "by_family": {family: dict(counter) for family, counter in sorted(by_family.items())},
        "by_atom_class": {
            cls: {
                "true": counts["true"],
                "matched": counts["matched"],
                "recall": counts["matched"] / max(1, counts["true"]),
            }
            for cls, counts in sorted(by_atom_class.items())
        },
    }


def write_outputs(rows: list[dict[str, Any]], summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "heat_llm_top_effect_50_symbol_rows.json"
    rows_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        with (out_dir / "heat_llm_top_effect_50_symbol_rows.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / "heat_llm_top_effect_50_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md = [
        "# 006 Heat top-effect LLM 50-evolution symbolic result",
        "",
        "이 문서는 `f≠0`과 `f=0` counterfactual 차이가 가장 큰 heat 케이스들을 실제 LLM iterative SR로 `evolution_num=50` 실행한 결과입니다.",
        "",
        "- 숫자 표기: 수식 안 숫자는 표시용으로 소수 둘째 자리까지, 그 외 수치 지표는 scientific notation입니다.",
        "- 핵심 판정: NMSE/correlation이 아니라 true `f`와 LLM best `f`의 primitive symbol class와 내부 파라미터가 맞는지입니다.",
        "- amplitude 계수는 basis가 정확히 정렬된 경우가 아니면 비교가 무의미해서, 여기서는 Gaussian center/sigma, trig k/phase, step center/sharpness 같은 내부 symbolic parameter만 판정합니다.",
        "",
        "## 요약",
        "",
        f"- 완료 row 수: `{summary['rows']}`",
        f"- status counts: `{summary['status_counts']}`",
        f"- 모든 true symbol class 포함: `{summary['all_symbol_classes_present']}` / `{summary['rows']}`",
        f"- 모든 true atom parameter 매칭: `{summary['all_parameters_matched']}` / `{summary['rows']}`",
        f"- clean exact-ish match: `{summary['clean_exactish_match']}` / `{summary['rows']}`",
        f"- atom parameter recall = 1: `{summary['atom_parameter_recall_eq_1']}` / `{summary['rows']}`",
        f"- symbol class recall = 1: `{summary['symbol_class_recall_eq_1']}` / `{summary['rows']}`",
        "",
        "## 케이스별 결과",
        "",
        "| rank | case | family | status | best iter | symbol recall | atom/param recall | missing symbols | supplementary OOD NMSE |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in sorted(rows, key=lambda item: item["selection_rank"]):
        md.append(
            f"| {row['selection_rank']} | `{row['name']}` | {row['family']} | {row['status']} | "
            f"{row['best_iteration']} | {fmt_metric(row['symbol_class_recall'])} | "
            f"{fmt_metric(row['atom_parameter_recall'])} | {row['missing_symbol_classes'] or '-'} | "
            f"{fmt_metric(row['nmse_ood_supplement'])} |"
        )
    md.extend(["", "## 수식 비교", ""])
    for row in sorted(rows, key=lambda item: item["selection_rank"]):
        md.extend(
            [
                f"### {row['selection_rank']}. {row['name']} — {row['family']}",
                "",
                f"- status: `{row['status']}`",
                f"- best iteration: `{row['best_iteration']}` / `{row['evolution_num']}`",
                f"- symbol class recall / atom parameter recall: `{fmt_metric(row['symbol_class_recall'])}` / `{fmt_metric(row['atom_parameter_recall'])}`",
                f"- missing symbol classes: `{row['missing_symbol_classes'] or '-'}`",
                f"- missing atoms: `{row['missing_atoms'] or '-'}`",
                f"- extra proposal atoms: `{row['extra_proposal_atoms'] or '-'}`",
                f"- 정답 f: `{row['display_true_f_expr']}`",
                f"- LLM best f: `{row['display_proposal_expr']}`",
                "",
            ]
        )
    md.extend(
        [
            "## Row-level files",
            "",
            "- `heat_llm_top_effect_50_symbol_rows.json`",
            "- `heat_llm_top_effect_50_symbol_rows.csv`",
            "- `heat_llm_top_effect_50_summary.json`",
        ]
    )
    (out_dir / "006_HEAT_LLM_TOP_EFFECT_50_SYMBOLIC_RESULT.md").write_text(
        "\n".join(md) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--case-rows", type=Path, default=DEFAULT_CASE_ROWS)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve() if args.run_dir else latest_run_dir(args.output_dir)
    reports = final_reports(run_dir)
    cases = case_order(args.case_rows)
    rows = [
        row_from_report(problem, path, args.data_root, cases.get(problem))
        for problem, path in sorted(reports.items(), key=lambda kv: int((cases.get(kv[0]) or {}).get("selection_rank") or 999999))
    ]
    summary = summarize(rows, run_dir)
    write_outputs(rows, summary, run_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
