"""Write Experiment 4 ID_02 50-iteration result summary.

This script combines per-model result JSON files with final reports under logs/.
It is safe to run while long model sweeps are still running; incomplete models are
marked as running with their latest completed iteration.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PROBLEM = "ID_02"
EVOLUTION_NUM = 50
MODELS = [
    "openai/gpt-4o-mini",
    "deepseek/deepseek-v4-flash",
    "z-ai/glm-4.7-flash",
    "qwen/qwen3-8b",
    "meta-llama/llama-3.1-8b-instruct",
]


def safe_model_name(model: str) -> str:
    return model.replace("/", "_")


def latest_log_dir(model: str) -> Path | None:
    dirs = glob.glob(str(PROJECT_ROOT / "logs" / PROBLEM / safe_model_name(model) / "desc_de_*"))
    return Path(max(dirs, key=os.path.getmtime)) if dirs else None


def latest_completed_iter(logdir: Path | None) -> int | None:
    if not logdir:
        return None
    run_log = logdir / "run.log"
    text = run_log.read_text(errors="ignore") if run_log.exists() else ""
    iterations = [int(m.group(1)) for m in re.finditer(r"\[iteration (\d+)/50\]", text)]
    return max(iterations) if iterations else None


def build_rows() -> list[dict]:
    rows = []
    for model in MODELS:
        result_path = OUT / f"result_{PROBLEM}_{safe_model_name(model)}.json"
        logdir = latest_log_dir(model)
        final_report = logdir / "report" / "final_report.json" if logdir else None
        row = {
            "model": model,
            "status": "running",
            "evolution_num": EVOLUTION_NUM,
            "completed_iter": latest_completed_iter(logdir),
            "best_iteration": None,
            "id_nmse_grid": None,
            "id_nmse_final_t": None,
            "ood_nmse_grid": None,
            "ood_nmse_final_t": None,
            "coeff_rmse": None,
            "elapsed_sec": None,
            "report_path": str(final_report) if final_report else None,
            "result_path": str(result_path.relative_to(PROJECT_ROOT)) if result_path.exists() else None,
        }
        if final_report and final_report.exists():
            report = json.loads(final_report.read_text())
            evolution_num = report.get("evolution_num") or (report.get("config") or {}).get("evolution_num")
            if evolution_num == EVOLUTION_NUM:
                row["status"] = "completed"
                row["completed_iter"] = EVOLUTION_NUM
                row["best_iteration"] = report.get("best_iteration") or None
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    if result.get("report_path") == str(final_report):
                        dataset = result.get("dataset_nmse") or {}
                        row["coeff_rmse"] = result.get("coeff_rmse")
                        row["elapsed_sec"] = result.get("elapsed_sec")
                        row["id_nmse_grid"] = (dataset.get("in_dist") or {}).get("nmse_ood")
                        row["id_nmse_final_t"] = (dataset.get("in_dist") or {}).get("nmse_final_t")
                        row["ood_nmse_grid"] = (dataset.get("ood") or {}).get("nmse_ood")
                        row["ood_nmse_final_t"] = (dataset.get("ood") or {}).get("nmse_final_t")
        rows.append(row)
    return rows


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def write_outputs(rows: list[dict]) -> None:
    (OUT / "results_ID_02_50iter_status.json").write_text(
        json.dumps({"problem": PROBLEM, "evolution_num": EVOLUTION_NUM, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    with (OUT / "results_ID_02_50iter_status.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Experiment 4 ID_02 lightweight LLM sweep results (50 iter)",
        "",
        "- Problem: `ID_02`",
        "- Evaluation: final LLM-proposed `f` is used in the numerical wave PDE solver, then compared to ID/OOD datasets with NMSE.",
        "- Iteration budget: `50` per model",
        "- Heavy models excluded from final pass: 32B/70B-class models.",
        "",
        "## Current status",
        "",
        "| Model | Status | Completed iter | Best iter | ID NMSE | OOD NMSE | OOD final-t NMSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['model']}` | {row['status']} | {fmt(row['completed_iter'])} | "
            f"{fmt(row['best_iteration'])} | {fmt(row['id_nmse_grid'])} | "
            f"{fmt(row['ood_nmse_grid'])} | {fmt(row['ood_nmse_final_t'])} |"
        )
    lines.extend(["", "## Artifact paths", ""])
    for row in rows:
        lines.append(f"- `{row['model']}`")
        lines.append(f"  - report: `{row['report_path'] or 'pending'}`")
        lines.append(f"  - result: `{row['result_path'] or 'pending'}`")
    lines.extend([
        "",
        "## Notes",
        "",
        "- Models marked `running` are still executing; rerun this script after completion to refresh the table.",
        "- Earlier 4-iteration preview results were archived under `experiments/05_legacy/id_02_open_llm_sweep/archive_iter4/`.",
    ])
    (OUT / "results_ID_02_50iter.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    rows = build_rows()
    write_outputs(rows)
    print(OUT / "results_ID_02_50iter.md")
