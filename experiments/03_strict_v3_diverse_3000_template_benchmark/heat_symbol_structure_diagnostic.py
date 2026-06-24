#!/usr/bin/env python3
"""Per-case symbolic/structural diagnostic for strict_v3_diverse heat recovery.

This is still LLM-free: the "proposal" side is the blind dictionary expression
used by ``heat_recovery_audit.py``.  The diagnostic asks whether that proposal
uses similar primitive symbols and broad structure to the ground-truth forcing
formula, one heat case at a time.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
THIS_DIR = Path(__file__).resolve().parent
for _path in (THIS_DIR, PROJECT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from heat_recovery_audit import (  # noqa: E402
    corr,
    dictionary_predict,
    eval_expr,
    nmse,
    quantiles,
)


FAMILY_REQUIRED: dict[str, set[str]] = {
    "poly_centered": {"polynomial"},
    "fourier_combo": {"fourier"},
    "gaussian_mixture": {"gaussian"},
    "rational_mixture": {"rational"},
    "smooth_step_combo": {"step"},
    "localized_wave_packet": {"gaussian", "fourier", "localized_product"},
    "boundary_layer": {"boundary"},
    "product_poly_fourier": {"polynomial", "fourier", "product"},
    "nested_trig_modulation": {"fourier", "nested_trig"},
    "multiscale_hybrid": {"fourier", "multiscale"},
    "chirp_phase": {"chirp", "fourier"},
    "sqrt_boundary_mix": {"sqrt"},
}


def _contains(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def expr_features(expr: str) -> set[str]:
    text = expr.replace(" ", "")
    features: set[str] = set()

    if _contains(r"(?<![A-Za-z_])(?:np\.)?sin\(", text):
        features.update({"sin", "fourier"})
    if _contains(r"(?<![A-Za-z_])(?:np\.)?cos\(", text):
        features.update({"cos", "fourier"})
    if _contains(r"(?<![A-Za-z_])(?:np\.)?tan\(", text):
        features.add("tan")
    if _contains(r"(?<![A-Za-z_])(?:np\.)?tanh\(", text):
        features.update({"tanh", "step"})
    if _contains(r"(?<![A-Za-z_])(?:np\.)?exp\(", text):
        features.add("exp")
    if _contains(r"(?<![A-Za-z_])(?:np\.)?sqrt\(", text):
        features.add("sqrt")

    if "1/(1+" in text or "/(1+" in text:
        if "exp(" in text:
            features.add("step")
        else:
            features.add("rational")
    if re.search(r"\(\s*x0?\s*[-+]", text) or "**" in text or "x0**" in text:
        features.add("polynomial")
    if "x*x" in text or "x0*x0" in text or "x**2" in text or "x0**2" in text:
        if "sin(" in text or "cos(" in text or "np.sin(" in text or "np.cos(" in text:
            features.add("chirp")
    if "exp(-((x-" in text or "exp(-((x0-" in text:
        features.update({"gaussian", "localized"})
    if "exp(-(x/" in text or "exp(-(x0/" in text or "exp(-((1-x)" in text or "exp(-((1-x0)" in text:
        features.update({"boundary", "localized"})
    if ("sin(" in text or "cos(" in text or "np.sin(" in text or "np.cos(" in text) and "exp(" in text:
        features.add("localized_product")
    if "*" in text and ("sin(" in text or "cos(" in text or "np.sin(" in text or "np.cos(" in text):
        features.add("product")
    return features


def candidate_required_features(meta: dict[str, Any]) -> set[str]:
    generation = meta.get("generation") or {}
    cand = generation.get("candidate_metadata") or {}
    family = str(cand.get("family") or generation.get("candidate_family") or "")
    required = set(FAMILY_REQUIRED.get(family, set()))
    skeleton = cand.get("skeleton") if isinstance(cand.get("skeleton"), dict) else {}
    config = skeleton.get("config") if isinstance(skeleton.get("config"), dict) else {}

    if family == "gaussian_mixture" and config.get("with_poly"):
        required.add("polynomial")
    if family == "boundary_layer" and config.get("carrier") not in {None, "", "none"}:
        required.add("fourier")
    if family == "product_poly_fourier" and config.get("envelope") == "sqrt":
        required.add("sqrt")
    if family == "nested_trig_modulation" and config.get("with_poly"):
        required.add("polynomial")
    if family == "multiscale_hybrid":
        component = str(config.get("component") or "")
        if component == "gaussian":
            required.add("gaussian")
        elif component == "rational":
            required.add("rational")
        elif component == "step":
            required.add("step")
    if family == "chirp_phase" and config.get("envelope") == "gaussian":
        required.add("gaussian")
    if family == "sqrt_boundary_mix" and config.get("carrier") not in {None, "", "none"}:
        required.add("fourier")
    return required


def row_status(*, structure_recall: float, symbol_recall: float, dictionary_corr: float | None) -> str:
    c = float(dictionary_corr) if dictionary_corr is not None and math.isfinite(float(dictionary_corr)) else -1.0
    if structure_recall >= 0.999 and symbol_recall >= 0.80 and c >= 0.85:
        return "strong_symbolic_structure"
    if structure_recall >= 0.999 and c >= 0.85:
        return "structure_ok_symbol_partial"
    if structure_recall >= 0.50 and c >= 0.70:
        return "partial_structure"
    if c >= 0.85:
        return "shape_ok_structure_miss"
    return "weak_structure"


def diagnostic(root: Path, output_dir: Path, top_k: int) -> dict[str, Any]:
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    accepted = summary.get("accepted") or []
    rows: list[dict[str, Any]] = []
    by_family: dict[str, Counter[str]] = defaultdict(Counter)
    missing_feature_counts: Counter[str] = Counter()

    for rec in accepted:
        name = rec["name"]
        meta = json.loads((root / "json" / f"{name}.json").read_text(encoding="utf-8"))
        generation = meta.get("generation") or {}
        cand_meta = generation.get("candidate_metadata") or {}
        family = str(cand_meta.get("family") or generation.get("candidate_family") or "")
        expr = str((meta.get("f") or meta.get("forcing_term") or {}).get("python", ""))
        train = pd.read_csv(root / "sr" / name / f"{name}_train.csv")
        x = train["x0"].to_numpy(dtype=float)
        sr_target = train["x0_t"].to_numpy(dtype=float)
        true_f = eval_expr(expr, x)
        pred, selected, _ = dictionary_predict(x, sr_target, top_k=top_k)
        selected_exprs = [str(term["expr"]) for term in selected]
        proposal = " + ".join(f"({term['coeff']:.8g})*({term['expr']})" for term in selected)

        true_symbols = expr_features(expr)
        true_required = candidate_required_features(meta)
        # Required features are structural symbols too, even when the expression
        # implements them through lower-level functions such as exp/logistic.
        true_all = set(true_symbols) | set(true_required)
        pred_symbols = expr_features(proposal) | set().union(*(expr_features(e) for e in selected_exprs))

        structure_matched = true_required & pred_symbols
        symbols_matched = true_all & pred_symbols
        missing_required = sorted(true_required - pred_symbols)
        missing_symbols = sorted(true_all - pred_symbols)
        for feat in missing_required:
            missing_feature_counts[feat] += 1

        structure_recall = len(structure_matched) / max(1, len(true_required))
        symbol_recall = len(symbols_matched) / max(1, len(true_all))
        symbol_precision = len(symbols_matched) / max(1, len(pred_symbols))
        dictionary_corr = corr(pred, true_f)
        dictionary_nmse = nmse(pred, true_f)
        status = row_status(
            structure_recall=structure_recall,
            symbol_recall=symbol_recall,
            dictionary_corr=dictionary_corr,
        )
        by_family[family][status] += 1

        div = rec.get("diversity") if isinstance(rec.get("diversity"), dict) else {}
        rows.append(
            {
                "name": name,
                "candidate_id": rec.get("candidate_id"),
                "family": family,
                "case_token": div.get("case_token"),
                "true_required_structure": ",".join(sorted(true_required)),
                "predicted_structure_symbols": ",".join(sorted(pred_symbols)),
                "matched_structure": ",".join(sorted(structure_matched)),
                "missing_required_structure": ",".join(missing_required),
                "true_symbols": ",".join(sorted(true_all)),
                "matched_symbols": ",".join(sorted(symbols_matched)),
                "missing_symbols": ",".join(missing_symbols),
                "symbol_recall": symbol_recall,
                "symbol_precision": symbol_precision,
                "structure_recall": structure_recall,
                "dictionary_corr_vs_true": dictionary_corr,
                "dictionary_nmse_vs_true": dictionary_nmse,
                "status": status,
                "true_f_expr": expr,
                "proposal_expr": proposal,
                "selected_terms": " ; ".join(selected_exprs),
            }
        )

    status_counts = Counter(str(row["status"]) for row in rows)
    result = {
        "root": str(root),
        "rows": len(rows),
        "top_k": top_k,
        "status_counts": dict(sorted(status_counts.items())),
        "symbol_recall": quantiles([float(row["symbol_recall"]) for row in rows]),
        "structure_recall": quantiles([float(row["structure_recall"]) for row in rows]),
        "dictionary_corr_vs_true": quantiles([float(row["dictionary_corr_vs_true"]) for row in rows]),
        "dictionary_nmse_vs_true": quantiles([float(row["dictionary_nmse_vs_true"]) for row in rows]),
        "structure_recall_eq_1": sum(1 for row in rows if float(row["structure_recall"]) >= 0.999),
        "structure_recall_ge_0_5": sum(1 for row in rows if float(row["structure_recall"]) >= 0.5),
        "symbol_recall_eq_1": sum(1 for row in rows if float(row["symbol_recall"]) >= 0.999),
        "symbol_recall_ge_0_8": sum(1 for row in rows if float(row["symbol_recall"]) >= 0.8),
        "symbol_recall_ge_0_5": sum(1 for row in rows if float(row["symbol_recall"]) >= 0.5),
        "missing_required_feature_counts": dict(sorted(missing_feature_counts.items())),
        "by_family": {family: dict(counter) for family, counter in sorted(by_family.items())},
        "weakest_rows": sorted(
            [
                {
                    "name": row["name"],
                    "family": row["family"],
                    "status": row["status"],
                    "structure_recall": row["structure_recall"],
                    "symbol_recall": row["symbol_recall"],
                    "corr": row["dictionary_corr_vs_true"],
                    "missing_required_structure": row["missing_required_structure"],
                }
                for row in rows
            ],
            key=lambda row: (
                float(row["structure_recall"]),
                float(row["symbol_recall"]),
                float(row["corr"] or -1),
            ),
        )[:20],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "heat_symbol_structure_rows.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "heat_symbol_structure_rows.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (output_dir / "heat_symbol_structure_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    md = [
        "# Heat symbol/structure diagnostic",
        "",
        "This compares each true heat forcing formula against the blind dictionary proposal used in the heat recovery audit.",
        "",
        "Important: this is not an LLM formula-match score. It is a per-case diagnostic for whether the recovered proposal uses similar primitive symbols and broad structure.",
        "",
        "## Summary",
        "",
        f"- Rows checked: {result['rows']}",
        f"- Top-k dictionary terms per row: {top_k}",
        f"- Status counts: `{result['status_counts']}`",
        f"- Full required-structure recall: {result['structure_recall_eq_1']} / {result['rows']}",
        f"- Required-structure recall >= 0.5: {result['structure_recall_ge_0_5']} / {result['rows']}",
        f"- Full symbol recall: {result['symbol_recall_eq_1']} / {result['rows']}",
        f"- Symbol recall >= 0.8: {result['symbol_recall_ge_0_8']} / {result['rows']}",
        f"- Symbol recall >= 0.5: {result['symbol_recall_ge_0_5']} / {result['rows']}",
        f"- Dictionary corr quantiles: `{result['dictionary_corr_vs_true']}`",
        f"- Dictionary NMSE quantiles: `{result['dictionary_nmse_vs_true']}`",
        f"- Missing required feature counts: `{result['missing_required_feature_counts']}`",
        "",
        "## By family",
        "",
        "| family | status counts |",
        "| --- | --- |",
    ]
    for family, counter in result["by_family"].items():
        md.append(f"| {family} | `{counter}` |")
    md.extend(
        [
            "",
            "## Weakest 20 rows",
            "",
            "| name | family | status | structure recall | symbol recall | corr | missing required structure |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in result["weakest_rows"]:
        md.append(
            "| {name} | {family} | {status} | {structure_recall:.2f} | {symbol_recall:.2f} | {corr:.3f} | {missing_required_structure} |".format(
                **row
            )
        )
    md.extend(
        [
            "",
            "## Row-level files",
            "",
            "- `heat_symbol_structure_rows.csv`: all 300 rows with true symbols, proposal symbols, matched/missing structure, true formula, and proposal formula.",
            "- `heat_symbol_structure_rows.json`: same content as JSON.",
        ]
    )
    (output_dir / "002_HEAT_SYMBOL_STRUCTURE_DIAGNOSTIC.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/benchmarks/strict_v3_diverse_300x2/heat"))
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/03_strict_v3_diverse_3000_template_benchmark/002_heat_symbol_structure_diagnostic"),
    )
    ap.add_argument("--top-k", type=int, default=12)
    args = ap.parse_args()
    result = diagnostic(args.root, args.output_dir, args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
