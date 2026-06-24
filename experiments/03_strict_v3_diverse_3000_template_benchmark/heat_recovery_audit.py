#!/usr/bin/env python3
"""Audit strict_v3_diverse heat forcing recoverability.

This is LLM-free.  It answers two separate questions:

1. Did preprocessing produce an SR forcing target that matches the true scaled
   f(x) recorded in metadata?  This checks that the generated heat data makes
   f numerically observable from the PDE residual/solver trace.
2. How far does a simple blind dictionary baseline get without seeing the true
   formula?  This is a lower-bound sanity check, not the official LLM result.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SAFE_GLOBALS = {"__builtins__": {}}
SAFE_FUNCS = {
    "np": np,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "tanh": np.tanh,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "log": np.log,
    "pi": math.pi,
}


def eval_expr(expr: str, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    arr = np.asarray(eval(expr, SAFE_GLOBALS, {**SAFE_FUNCS, "x": x, "x0": x}), dtype=float)
    if arr.shape == ():
        arr = np.full_like(x, float(arr), dtype=float)
    return np.broadcast_to(arr, x.shape).astype(float, copy=False)


def nmse(pred: np.ndarray, true: np.ndarray) -> float | None:
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    denom = float(np.sum(true * true))
    if denom <= 0.0:
        return None
    return float(np.sum((pred - true) ** 2) / denom)


def corr(pred: np.ndarray, true: np.ndarray) -> float | None:
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    p = pred - float(np.mean(pred))
    t = true - float(np.mean(true))
    denom = float(np.linalg.norm(p) * np.linalg.norm(t))
    if denom <= 0.0:
        return None
    return float(np.dot(p, t) / denom)


def calibrated_nmse(pred: np.ndarray, true: np.ndarray) -> float | None:
    try:
        a, b = np.linalg.lstsq(np.vstack([pred, np.ones_like(pred)]).T, true, rcond=None)[0]
    except Exception:
        return None
    return nmse(a * pred + b, true)


def quantiles(values: list[float | None]) -> dict[str, float | None]:
    vals = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not vals:
        return {"min": None, "p10": None, "median": None, "p90": None, "max": None}
    def q(p: float) -> float:
        return vals[min(len(vals) - 1, max(0, round((len(vals) - 1) * p)))]
    return {"min": vals[0], "p10": q(0.10), "median": q(0.50), "p90": q(0.90), "max": vals[-1]}


def make_dictionary() -> list[tuple[str, str]]:
    terms: list[tuple[str, str]] = [("const", "1"), ("x", "x0"), ("x2", "x0**2"), ("x3", "x0**3"), ("x4", "x0**4"), ("center", "x0-0.5"), ("center2", "(x0-0.5)**2"), ("center3", "(x0-0.5)**3")]
    for k in range(1, 13):
        terms.append((f"sin{k}", f"np.sin({k}*np.pi*x0)"))
        terms.append((f"cos{k}", f"np.cos({k}*np.pi*x0)"))
    centers = [0.08, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.92]
    widths = [0.045, 0.075, 0.12, 0.18, 0.26]
    for c in centers:
        for w in widths:
            base = f"np.exp(-((x0-{c})/{w})**2)"
            terms.append((f"gauss_c{c:.2f}_w{w:.3f}", base))
            for k in (2, 3, 5, 7, 9):
                terms.append((f"locsin{k}_c{c:.2f}_w{w:.3f}", f"np.sin({k}*np.pi*x0)*{base}"))
                terms.append((f"loccos{k}_c{c:.2f}_w{w:.3f}", f"np.cos({k}*np.pi*x0)*{base}"))
    for c in centers:
        for sharp in [6.0, 12.0, 24.0, 48.0]:
            terms.append((f"tanh_c{c:.2f}_s{sharp:.0f}", f"np.tanh({sharp}*(x0-{c}))"))
    for c in centers:
        for a in [8.0, 20.0, 45.0, 90.0, 180.0]:
            terms.append((f"rat_c{c:.2f}_a{a:.0f}", f"1/(1+{a}*(x0-{c})**2)"))
    # Boundary and mild chirp features used only as a blind, generic basis.
    for w in [0.045, 0.075, 0.12, 0.20]:
        edge = f"np.exp(-(x0/{w})**2)+np.exp(-((1-x0)/{w})**2)"
        terms.append((f"edge_w{w:.3f}", edge))
        for k in [2, 3, 5, 7, 9]:
            terms.append((f"edgecos{k}_w{w:.3f}", f"np.cos({k}*np.pi*x0)*({edge})"))
            terms.append((f"edgesin{k}_w{w:.3f}", f"np.sin({k}*np.pi*x0)*({edge})"))
    for k in [1, 2, 3, 4, 5, 7, 9]:
        terms.append((f"chirpsin{k}", f"np.sin({k}*np.pi*x0*x0)"))
        terms.append((f"chirpcos{k}", f"np.cos({k}*np.pi*x0*x0)"))
    return terms


def dictionary_predict(x: np.ndarray, y: np.ndarray, top_k: int) -> tuple[np.ndarray, list[dict[str, Any]], float | None]:
    terms = make_dictionary()
    basis = []
    kept = []
    for term_id, expr in terms:
        try:
            v = eval_expr(expr, x)
        except Exception:
            continue
        if np.all(np.isfinite(v)) and float(np.std(v)) > 1e-12:
            basis.append(v)
            kept.append((term_id, expr))
    B = np.vstack(basis).T
    # Rank by absolute univariate normalized correlation/contribution.
    yc = y - float(np.mean(y))
    scores = []
    for j in range(B.shape[1]):
        bj = B[:, j] - float(np.mean(B[:, j]))
        denom = float(np.linalg.norm(bj) * np.linalg.norm(yc))
        score = 0.0 if denom <= 0 else abs(float(np.dot(bj, yc) / denom))
        scores.append(score)
    order = np.argsort(-np.asarray(scores))[:top_k]
    X = np.column_stack([np.ones_like(x), B[:, order]])
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=1e-10)
    pred = X @ coeffs
    selected = []
    for coeff, idx in zip(coeffs[1:], order):
        term_id, expr = kept[int(idx)]
        selected.append({"term_id": term_id, "expr": expr, "coeff": float(coeff), "rank_score": float(scores[int(idx)])})
    return pred, selected, nmse(pred, y)


def _formula_family(meta: dict[str, Any]) -> str:
    return str(((meta.get("generation") or {}).get("candidate_metadata") or {}).get("family") or "")


def audit(root: Path, output_dir: Path, sample_count: int, top_k: int) -> dict[str, Any]:
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    accepted = summary.get("accepted") or []
    rows = []
    for idx, rec in enumerate(accepted, start=1):
        name = rec["name"]
        meta = json.loads((root / "json" / f"{name}.json").read_text(encoding="utf-8"))
        expr = (meta.get("f") or meta.get("forcing_term") or {}).get("python", "")
        train = pd.read_csv(root / "sr" / name / f"{name}_train.csv")
        x = train["x0"].to_numpy(dtype=float)
        sr_target = train["x0_t"].to_numpy(dtype=float)
        true_f = eval_expr(expr, x)
        residual_nmse = nmse(sr_target, true_f)
        residual_corr = corr(sr_target, true_f)
        row = {
            "name": name,
            "candidate_id": rec.get("candidate_id"),
            "family": _formula_family(meta),
            "case_token": ((rec.get("diversity") or {}).get("case_token")),
            "f_scale": rec.get("f_scale"),
            "effect_rel_id": rec.get("effect_rel_id"),
            "effect_rel_ood": rec.get("effect_rel_ood"),
            "effect_rel_late_ood": rec.get("effect_rel_late_ood"),
            "sr_target_vs_true_nmse": residual_nmse,
            "sr_target_vs_true_corr": residual_corr,
            "sr_target_status": "ok" if residual_nmse is not None and residual_nmse <= 1e-8 and residual_corr is not None and residual_corr >= 0.999999 else "check",
        }
        if idx <= sample_count:
            pred, selected, dict_nmse = dictionary_predict(x, sr_target, top_k=top_k)
            row.update({
                "dictionary_topk": top_k,
                "dictionary_nmse_vs_true": nmse(pred, true_f),
                "dictionary_corr_vs_true": corr(pred, true_f),
                "dictionary_calibrated_nmse_vs_true": calibrated_nmse(pred, true_f),
                "dictionary_selected_exprs": " ; ".join(t["expr"] for t in selected[:top_k]),
                "dictionary_fit_nmse_vs_sr_target": dict_nmse,
            })
        rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "heat_recovery_rows.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    (output_dir / "heat_recovery_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    sr_rows = rows
    dict_rows = [r for r in rows if r.get("dictionary_corr_vs_true") is not None]
    result = {
        "root": str(root),
        "accepted_count": len(rows),
        "sample_count_dictionary": len(dict_rows),
        "top_k": top_k,
        "sr_target_vs_true_nmse": quantiles([r.get("sr_target_vs_true_nmse") for r in sr_rows]),
        "sr_target_vs_true_corr": quantiles([r.get("sr_target_vs_true_corr") for r in sr_rows]),
        "sr_target_ok_count": sum(1 for r in sr_rows if r.get("sr_target_status") == "ok"),
        "dictionary_corr_vs_true": quantiles([r.get("dictionary_corr_vs_true") for r in dict_rows]),
        "dictionary_nmse_vs_true": quantiles([r.get("dictionary_nmse_vs_true") for r in dict_rows]),
        "dictionary_calibrated_nmse_vs_true": quantiles([r.get("dictionary_calibrated_nmse_vs_true") for r in dict_rows]),
        "dictionary_corr_ge_085": sum(1 for r in dict_rows if float(r.get("dictionary_corr_vs_true") or -1) >= 0.85),
        "dictionary_corr_ge_070": sum(1 for r in dict_rows if float(r.get("dictionary_corr_vs_true") or -1) >= 0.70),
        "worst_sr_target": sorted(sr_rows, key=lambda r: float(r.get("sr_target_vs_true_nmse") or 0), reverse=True)[:10],
        "worst_dictionary": sorted(dict_rows, key=lambda r: float(r.get("dictionary_corr_vs_true") or -2))[:10],
    }
    (output_dir / "heat_recovery_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# strict_v3_diverse heat recovery audit",
        "",
        "LLM-free audit for whether generated heat data exposes the forcing `f` strongly enough to recover.",
        "",
        "## SR target vs true scaled f",
        f"- Rows checked: {len(rows)}",
        f"- Exact/near-exact SR target rows: {result['sr_target_ok_count']} / {len(rows)}",
        f"- NMSE quantiles: `{result['sr_target_vs_true_nmse']}`",
        f"- Correlation quantiles: `{result['sr_target_vs_true_corr']}`",
        "",
        "## Blind dictionary baseline (sanity lower bound)",
        f"- Sample rows: {len(dict_rows)}",
        f"- Top-k terms: {top_k}",
        f"- Corr quantiles: `{result['dictionary_corr_vs_true']}`",
        f"- NMSE quantiles: `{result['dictionary_nmse_vs_true']}`",
        f"- Corr >= 0.85: {result['dictionary_corr_ge_085']} / {len(dict_rows)}",
        f"- Corr >= 0.70: {result['dictionary_corr_ge_070']} / {len(dict_rows)}",
        "",
        "Interpretation: SR-target audit should be near exact; dictionary baseline is intentionally blind and only a lower-bound, not the final LLM symbolic result.",
    ]
    (output_dir / "001_HEAT_RECOVERY_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/benchmarks/strict_v3_diverse_300x2/heat"))
    ap.add_argument("--output-dir", type=Path, default=Path("experiments/03_strict_v3_diverse_3000_template_benchmark/001_heat_recovery_audit"))
    ap.add_argument("--sample-count", type=int, default=60)
    ap.add_argument("--top-k", type=int, default=12)
    args = ap.parse_args()
    result = audit(args.root, args.output_dir, args.sample_count, args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
