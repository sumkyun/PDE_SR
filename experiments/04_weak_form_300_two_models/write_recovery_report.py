#!/usr/bin/env python3
"""Write a recovery-focused report for the 300 WBENCH weak-form run.

This report treats the run as f/g/PDE recovery, not as an LLM leaderboard.
It joins the 600 result rows with benchmark ground-truth f metadata, computes
best-per-problem recovery metrics, and writes a detailed Markdown report plus a
per-problem analysis CSV.
"""
from __future__ import annotations

import csv
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[1]
SUMMARY_CSV = ROOT / "summary.csv"
ACCEPTED_CSV = PROJECT_ROOT / "data/benchmarks/wave/accepted.csv"
F_CANDIDATES_CSV = PROJECT_ROOT / "data/benchmarks/wave/f_candidates.csv"
REPORT_MD = ROOT / "REPORT.md"
ANALYSIS_CSV = ROOT / "recovery_analysis.csv"

EXPECTED_CATEGORIES = {
    "single_gaussian": {"gaussian_bump"},
    "multi_gaussian": {"gaussian_bump"},
    "smooth_step": {"smooth_step"},
    "rational": {"rational"},
    "polynomial": {"polynomial"},
    "fourier_low": {"fourier"},
    "fourier_high": {"fourier"},
    "localized_oscillation": {"localized_oscillation"},
    "mixed_bump_fourier": {"gaussian_bump", "fourier"},
    "mixed_fourier_poly": {"fourier", "polynomial"},
    "mixed_all": {"fourier", "polynomial", "gaussian_bump", "rational"},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def selected_categories(exprs: str) -> set[str]:
    cats: set[str] = set()
    for expr in exprs.split(" ; "):
        expr = expr.strip()
        if not expr:
            continue
        has_trig = "np.sin" in expr or "np.cos" in expr
        has_exp = "np.exp" in expr
        if has_trig and has_exp:
            cats.add("localized_oscillation")
        elif has_trig:
            cats.add("fourier")
        if has_exp and not has_trig:
            cats.add("gaussian_bump")
        if "np.tanh" in expr:
            cats.add("smooth_step")
        if "1/(1+" in expr:
            cats.add("rational")
        if expr == "1" or (
            "x0" in expr
            and not any(token in expr for token in ["np.sin", "np.cos", "np.exp", "np.tanh", "1/(1+"])
        ):
            cats.add("polynomial")
    return cats


def true_fourier_primitives(expr: str) -> set[tuple[str, int]]:
    return {(m.group(1), int(m.group(2))) for m in re.finditer(r"(sin|cos)\((\d+)\*pi\*x\)", expr)}


def selected_global_fourier_primitives(exprs: str) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for expr in exprs.split(" ; "):
        if "np.exp" in expr:
            continue
        for m in re.finditer(r"np\.(sin|cos)\((\d+)\*np\.pi\*x0\)", expr):
            out.add((m.group(1), int(m.group(2))))
    return out


def true_localized_modes(expr: str, true_family: str) -> set[tuple[str, int]]:
    # Only the localized_oscillation generator has exp(...)*sin/cos(k*pi*x) as the native symbolic form.
    if true_family != "localized_oscillation":
        return set()
    return {(m.group(1), int(m.group(2))) for m in re.finditer(r"(sin|cos)\((\d+)\*pi\*x\)", expr)}


def selected_localized_modes(exprs: str) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for expr in exprs.split(" ; "):
        if "np.exp" not in expr:
            continue
        for m in re.finditer(r"np\.(sin|cos)\((\d+)\*np\.pi\*x0\)", expr):
            out.add((m.group(1), int(m.group(2))))
    return out


def fnum(row: dict[str, object], key: str) -> float:
    return float(row[key])  # type: ignore[arg-type]


def quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return math.nan
    idx = round(q * (len(sorted_vals) - 1))
    return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]


def stats(rows: list[dict[str, object]], field: str) -> dict[str, float]:
    vals = sorted(fnum(r, field) for r in rows)
    return {
        "n": float(len(vals)),
        "mean": statistics.mean(vals),
        "median": statistics.median(vals),
        "p25": quantile(vals, 0.25),
        "p75": quantile(vals, 0.75),
        "p90": quantile(vals, 0.90),
        "min": vals[0],
        "max": vals[-1],
    }


def fmt(x: float) -> str:
    if abs(x) != 0 and (abs(x) < 1e-3 or abs(x) >= 1e3):
        return f"{x:.3e}"
    return f"{x:.4f}"


def threshold_rows(rows: list[dict[str, object]], field: str, thresholds: list[float]) -> list[tuple[str, int, float]]:
    vals = [fnum(r, field) for r in rows]
    n = len(vals)
    out = []
    for thr in thresholds:
        c = sum(v <= thr for v in vals)
        out.append((fmt(thr), c, 100.0 * c / n))
    return out


def main() -> None:
    summary = read_csv(SUMMARY_CSV)
    accepted = {r["problem"]: r for r in read_csv(ACCEPTED_CSV)}
    candidates = {r["id"]: r for r in read_csv(F_CANDIDATES_CSV)}

    enriched: list[dict[str, object]] = []
    for row in summary:
        problem = row["problem"]
        candidate_id = accepted[problem]["candidate_id"]
        candidate = candidates[candidate_id]
        true_family = candidate["family"]
        expected = EXPECTED_CATEGORIES[true_family]
        selected = selected_categories(row["selected_exprs"])
        true_fourier = true_fourier_primitives(candidate["expr"]) if "fourier" in expected else set()
        selected_fourier = selected_global_fourier_primitives(row["selected_exprs"])
        true_loc = true_localized_modes(candidate["expr"], true_family)
        selected_loc = selected_localized_modes(row["selected_exprs"])
        enriched.append(
            {
                **row,
                "candidate_id": candidate_id,
                "true_family": true_family,
                "true_expr": candidate["expr"],
                "expected_categories": ";".join(sorted(expected)),
                "selected_categories": ";".join(sorted(selected)),
                "category_coverage": len(expected & selected) / len(expected),
                "category_full_coverage": expected <= selected,
                "category_strict_match": expected == selected,
                "fourier_primitive_recall": (
                    len(true_fourier & selected_fourier) / len(true_fourier) if true_fourier else ""
                ),
                "localized_mode_recall": len(true_loc & selected_loc) / len(true_loc) if true_loc else "",
            }
        )

    by_problem: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in enriched:
        by_problem[str(row["problem"])].append(row)
    best = [min(rows, key=lambda r: fnum(r, "f_nmse_ood")) for rows in by_problem.values()]
    best.sort(key=lambda r: str(r["problem"]))

    # Write per-problem CSV for auditability.
    csv_fields = [
        "problem",
        "candidate_id",
        "true_family",
        "model_alias",
        "selection_source",
        "f_nmse_ood",
        "forward_nmse_ood",
        "forward_nmse_ood_final_t",
        "g_abs_error",
        "expected_categories",
        "selected_categories",
        "category_coverage",
        "category_full_coverage",
        "category_strict_match",
        "fourier_primitive_recall",
        "localized_mode_recall",
        "selected_exprs",
        "true_expr",
    ]
    with ANALYSIS_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for row in best:
            writer.writerow({k: row.get(k, "") for k in csv_fields})

    f_stats = stats(best, "f_nmse_ood")
    fw_stats = stats(best, "forward_nmse_ood")
    fw_final_stats = stats(best, "forward_nmse_ood_final_t")
    g_stats = stats(best, "g_abs_error")
    all_f_stats = stats(enriched, "f_nmse_ood")
    all_fw_stats = stats(enriched, "forward_nmse_ood")

    family_lines: list[str] = []
    for family in sorted(EXPECTED_CATEGORIES):
        rows = [r for r in best if r["true_family"] == family]
        if not rows:
            continue
        fs = stats(rows, "f_nmse_ood")
        fws = stats(rows, "forward_nmse_ood")
        full = sum(bool(r["category_full_coverage"]) for r in rows)
        strict = sum(bool(r["category_strict_match"]) for r in rows)
        family_lines.append(
            f"| {family} | {len(rows)} | {fmt(fs['median'])} | {fmt(fs['mean'])} | {fmt(fws['median'])} | {full}/{len(rows)} | {strict}/{len(rows)} |"
        )

    f_recall_rows = [r for r in best if r["fourier_primitive_recall"] != ""]
    loc_recall_rows = [r for r in best if r["localized_mode_recall"] != ""]
    f_recall_mean = statistics.mean(float(r["fourier_primitive_recall"]) for r in f_recall_rows)
    f_recall_full = sum(float(r["fourier_primitive_recall"]) == 1.0 for r in f_recall_rows)
    loc_recall_mean = statistics.mean(float(r["localized_mode_recall"]) for r in loc_recall_rows) if loc_recall_rows else math.nan
    loc_recall_full = sum(float(r["localized_mode_recall"]) == 1.0 for r in loc_recall_rows)

    best_f_examples = sorted(best, key=lambda r: fnum(r, "f_nmse_ood"))[:8]
    worst_f_examples = sorted(best, key=lambda r: fnum(r, "f_nmse_ood"))[-8:]
    worst_fw_examples = sorted(best, key=lambda r: fnum(r, "forward_nmse_ood"))[-8:]

    def example_table(rows: list[dict[str, object]]) -> str:
        lines = ["| problem | family | f NMSE | forward OOD NMSE | selected categories |", "|---|---|---:|---:|---|"]
        for r in rows:
            lines.append(
                f"| {r['problem']} | {r['true_family']} | {fmt(fnum(r, 'f_nmse_ood'))} | {fmt(fnum(r, 'forward_nmse_ood'))} | {r['selected_categories']} |"
            )
        return "\n".join(lines)

    report = f"""# Weak-form 300 WBENCH recovery report

This report answers the recovery question: **how well did the run recover the true forcing term `f(x)` and boundary parameter `g`, and how close is the discovered `f` to the original generating formula?** It is not an LLM-vs-LLM leaderboard.

## Dataset and scoring view

- Benchmarks: 300 accepted `WBENCH_*` wave problems.
- Attempts available: 600 rows = 300 problems × 2 term-selection runs.
- Primary view below: **best recovered `f` per benchmark** using the lower `f_nmse_ood` among the two attempts. This answers whether the pipeline found a good forcing for each benchmark. Model provenance is retained in `{ANALYSIS_CSV.name}`.
- `f_nmse_ood`: numerical NMSE between discovered forcing `f_hat(x)` and true forcing `f*(x)` on the x-grid. Lower is better; this is the main formula-recovery score.
- `forward_nmse_ood`: NMSE after solving the PDE with discovered `f_hat,g_hat` and comparing the resulting OOD solution to the true OOD solution. Lower is better; this can be good even when `f` is not symbolically/numerically exact because the forward PDE map smooths and aliases forcing errors.

## Executive summary

- `g` recovery is essentially exact: median `|g-g*| = {fmt(g_stats['median'])}`, max `{fmt(g_stats['max'])}`.
- `f` formula recovery is **not exact** overall. Best-per-problem median `f_nmse_ood = {fmt(f_stats['median'])}` and mean `{fmt(f_stats['mean'])}`.
- Only **{sum(fnum(r, 'f_nmse_ood') <= 0.1 for r in best)}/{len(best)} ({100*sum(fnum(r, 'f_nmse_ood') <= 0.1 for r in best)/len(best):.1f}%)** benchmarks reach `f_nmse_ood <= 0.1`; **{sum(fnum(r, 'f_nmse_ood') <= 0.25 for r in best)}/{len(best)} ({100*sum(fnum(r, 'f_nmse_ood') <= 0.25 for r in best)/len(best):.1f}%)** reach `<= 0.25`.
- Forward OOD solution recovery is much better than direct `f` recovery: median `forward_nmse_ood = {fmt(fw_stats['median'])}`; **{sum(fnum(r, 'forward_nmse_ood') <= 0.1 for r in best)}/{len(best)} ({100*sum(fnum(r, 'forward_nmse_ood') <= 0.1 for r in best)/len(best):.1f}%)** are `<= 0.1`.
- Strict symbolic family match is **0/{len(best)}** in the best-per-problem view. The selected sparse dictionary almost always includes Fourier/localized-oscillation proxy terms even when the original formula is Gaussian, rational, polynomial, or smooth-step. Therefore the discovered expression is usually a **functional proxy**, not the original closed form.

## Aggregate recovery metrics: best per benchmark

| metric | n | median | mean | p25 | p75 | p90 | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| f NMSE | {len(best)} | {fmt(f_stats['median'])} | {fmt(f_stats['mean'])} | {fmt(f_stats['p25'])} | {fmt(f_stats['p75'])} | {fmt(f_stats['p90'])} | {fmt(f_stats['min'])} | {fmt(f_stats['max'])} |
| forward OOD NMSE | {len(best)} | {fmt(fw_stats['median'])} | {fmt(fw_stats['mean'])} | {fmt(fw_stats['p25'])} | {fmt(fw_stats['p75'])} | {fmt(fw_stats['p90'])} | {fmt(fw_stats['min'])} | {fmt(fw_stats['max'])} |
| forward OOD final-t NMSE | {len(best)} | {fmt(fw_final_stats['median'])} | {fmt(fw_final_stats['mean'])} | {fmt(fw_final_stats['p25'])} | {fmt(fw_final_stats['p75'])} | {fmt(fw_final_stats['p90'])} | {fmt(fw_final_stats['min'])} | {fmt(fw_final_stats['max'])} |
| abs(g-g*) | {len(best)} | {fmt(g_stats['median'])} | {fmt(g_stats['mean'])} | {fmt(g_stats['p25'])} | {fmt(g_stats['p75'])} | {fmt(g_stats['p90'])} | {fmt(g_stats['min'])} | {fmt(g_stats['max'])} |

## Threshold counts

### Direct forcing recovery `f_nmse_ood`

| threshold | count <= threshold | percent |
|---:|---:|---:|
"""
    for thr, count, pct in threshold_rows(best, "f_nmse_ood", [1e-3, 1e-2, 5e-2, 1e-1, 2.5e-1, 5e-1, 1.0]):
        report += f"| {thr} | {count}/{len(best)} | {pct:.1f}% |\n"

    report += """
### Forward OOD solution recovery `forward_nmse_ood`

| threshold | count <= threshold | percent |
|---:|---:|---:|
"""
    for thr, count, pct in threshold_rows(best, "forward_nmse_ood", [1e-3, 1e-2, 5e-2, 1e-1, 2.5e-1, 5e-1, 1.0]):
        report += f"| {thr} | {count}/{len(best)} | {pct:.1f}% |\n"

    full_coverage = sum(bool(r["category_full_coverage"]) for r in best)
    strict_match = sum(bool(r["category_strict_match"]) for r in best)
    report += f"""
## Symbolic / structural agreement with the original `f`

Exact string-level equality to the original generating formula is not expected here: the solver selects up to five terms from a fixed dictionary, while benchmark formulas have random coefficients, centers, widths, and mixed components. I therefore scored symbolic agreement at two levels:

1. **Category coverage:** whether selected terms include the expected primitive families from the original formula, e.g. Fourier, Gaussian bump, rational, polynomial, smooth step, localized oscillation.
2. **Strict category match:** selected primitive families equal the expected primitive families, with no extra proxy families.

Results, best per benchmark:

- Full category coverage: **{full_coverage}/{len(best)} ({100*full_coverage/len(best):.1f}%)**.
- Strict category match: **{strict_match}/{len(best)} ({100*strict_match/len(best):.1f}%)**.
- Fourier primitive recall where the true formula contains Fourier terms: mean `{f_recall_mean:.3f}`, exact/full recall `{f_recall_full}/{len(f_recall_rows)}`.
- Localized oscillation mode recall where applicable: mean `{loc_recall_mean:.3f}`, exact/full recall `{loc_recall_full}/{len(loc_recall_rows)}`.

Interpretation: the run often finds terms that make the PDE solution fit, but it usually does **not** reconstruct the human-readable generating formula. The strongest evidence is the high `f_nmse_ood` median and zero strict category matches in the primary view.

## Recovery by original f family

| true f family | n | median f NMSE | mean f NMSE | median forward OOD NMSE | category coverage full | strict category match |
|---|---:|---:|---:|---:|---:|---:|
"""
    report += "\n".join(family_lines)

    report += f"""

Family-level readout:

- Pure Fourier and localized-oscillation families often have good **forward** NMSE, but direct `f` NMSE remains moderate because the selected sparse basis rarely recovers all exact frequencies/coefficients.
- Gaussian, rational, polynomial, and smooth-step families are mostly represented by Fourier/localized proxy terms, not by their native symbolic forms.
- Mixed families are undercovered structurally because a five-term cap is too small for formulas containing several primitive classes.

## Examples

### Best direct f recoveries

{example_table(best_f_examples)}

### Worst direct f recoveries

{example_table(worst_f_examples)}

### Worst forward OOD recoveries

{example_table(worst_fw_examples)}

## All-attempt context

The primary analysis above uses the best of two available attempts per problem. Across all 600 attempts:

| metric | n | median | mean | p25 | p75 | p90 | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| f NMSE | {len(enriched)} | {fmt(all_f_stats['median'])} | {fmt(all_f_stats['mean'])} | {fmt(all_f_stats['p25'])} | {fmt(all_f_stats['p75'])} | {fmt(all_f_stats['p90'])} | {fmt(all_f_stats['min'])} | {fmt(all_f_stats['max'])} |
| forward OOD NMSE | {len(enriched)} | {fmt(all_fw_stats['median'])} | {fmt(all_fw_stats['mean'])} | {fmt(all_fw_stats['p25'])} | {fmt(all_fw_stats['p75'])} | {fmt(all_fw_stats['p90'])} | {fmt(all_fw_stats['min'])} | {fmt(all_fw_stats['max'])} |

## Bottom line

The benchmark run succeeds at recovering `g` and often produces forward solutions with acceptable OOD NMSE, but it does **not** reliably recover the original forcing formula `f(x)`. Direct forcing recovery is rough: median best-case `f_nmse_ood` is `{fmt(f_stats['median'])}`, and only **{sum(fnum(r, 'f_nmse_ood') <= 0.1 for r in best)}/{len(best)}** problems are below `0.1`. If the scientific target is equation discovery rather than forward prediction, the current sparse dictionary/selection pipeline needs stronger native basis coverage, coefficient/term-count flexibility, and a report criterion that optimizes true `f` recovery rather than only weak residual or forward solution fit.

## Files

- Best-per-problem audit CSV: `{ANALYSIS_CSV}`
- Original run summary CSV: `{SUMMARY_CSV}`
- Per-attempt JSON results: `{ROOT / 'results'}`
"""

    REPORT_MD.write_text(report, encoding="utf-8")
    print(f"WROTE {REPORT_MD}")
    print(f"WROTE {ANALYSIS_CSV}")
    print(f"best_n={len(best)} all_attempts={len(enriched)} median_f_nmse={f_stats['median']:.6g} median_forward_nmse={fw_stats['median']:.6g}")


if __name__ == "__main__":
    main()
