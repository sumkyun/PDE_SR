#!/usr/bin/env python3
"""Strict symbol/parameter comparison for heat forcing proposals.

This intentionally ignores NMSE/correlation.  It parses the true forcing and the
blind dictionary proposal into primitive symbolic atoms, then checks whether the
proposal contains the same function symbols with near-matching parameters.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?"


@dataclass(frozen=True)
class Atom:
    cls: str
    params: tuple[tuple[str, float | str], ...]
    raw: str

    def key_params(self) -> dict[str, float | str]:
        return dict(self.params)


def norm_expr(expr: str) -> str:
    text = expr.replace("np.pi", "pi").replace("x0", "x")
    text = re.sub(r"\s+", "", text)
    return text


def _center(sign: str, value: str) -> float:
    v = float(value)
    return v if sign == "-" else -v


def _add_unique(atoms: list[Atom], atom: Atom) -> None:
    if atom not in atoms:
        atoms.append(atom)


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Blank out already-parsed function bodies before generic polynomial parsing."""
    chars = list(text)
    for start, end in spans:
        for idx in range(max(0, start), min(len(chars), end)):
            chars[idx] = " "
    return "".join(chars)


def _span_overlaps(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(start < used_end and end > used_start for used_start, used_end in spans)


def parse_atoms(expr: str) -> list[Atom]:
    text = norm_expr(expr)
    atoms: list[Atom] = []
    occupied_spans: list[tuple[int, int]] = []

    # Chirp-like quadratic phase dictionary atoms, e.g. sin(3*pi*x*x).
    for m in re.finditer(rf"(sin|cos)\(({NUM})\*pi\*x(?:\*x|\*\*2)\)", text):
        occupied_spans.append(m.span())
        _add_unique(
            atoms,
            Atom("chirp", (("fn", m.group(1)), ("quadratic_k", float(m.group(2)))), m.group(0)),
        )

    # True chirp phase, e.g. sin(pi*(3*x + 1.4*x**2)).
    for m in re.finditer(rf"(sin|cos)\(pi\*\(({NUM})\*x([+-])({NUM})\*x\*\*2\)\)", text):
        occupied_spans.append(m.span())
        q = float(m.group(4)) if m.group(3) == "+" else -float(m.group(4))
        _add_unique(
            atoms,
            Atom("chirp", (("fn", m.group(1)), ("linear_k", float(m.group(2))), ("quadratic_q", q)), m.group(0)),
        )

    # Nested trig modulation, e.g. sin(5*pi*x+0.78*cos(1*pi*x)).
    nested_pat = rf"(sin|cos)\(({NUM})\*pi\*x([+-])({NUM})\*(sin|cos)\(({NUM})\*pi\*x\)\)"
    for m in re.finditer(nested_pat, text):
        occupied_spans.append(m.span())
        amp = float(m.group(4)) if m.group(3) == "+" else -float(m.group(4))
        _add_unique(
            atoms,
            Atom(
                "nested_trig",
                (
                    ("outer_fn", m.group(1)),
                    ("outer_k", float(m.group(2))),
                    ("inner_amp", amp),
                    ("inner_fn", m.group(5)),
                    ("inner_k", float(m.group(6))),
                ),
                m.group(0),
            ),
        )

    # Linear trig with optional constant phase, excluding already parsed chirps.
    lin_pat = rf"(sin|cos)\(\(?({NUM})\*pi\*x(?:([+-])({NUM}))?"
    for m in re.finditer(lin_pat, text):
        if _span_overlaps(m.span(), occupied_spans):
            continue
        raw = m.group(0)
        start = m.start()
        window = text[start : start + 80]
        if "*x*x" in window or "*x**2" in window:
            continue
        occupied_spans.append(m.span())
        phase = 0.0
        if m.group(3) and m.group(4):
            phase = float(m.group(4)) if m.group(3) == "+" else -float(m.group(4))
        _add_unique(
            atoms,
            Atom("trig", (("fn", m.group(1)), ("k", float(m.group(2))), ("phase", phase)), raw),
        )

    # Gaussian bumps.
    for m in re.finditer(rf"exp\(-\(\(x([+-])({NUM})\)/({NUM})\)\*\*2\)", text):
        occupied_spans.append(m.span())
        _add_unique(
            atoms,
            Atom("gaussian", (("center", _center(m.group(1), m.group(2))), ("sigma", float(m.group(3)))), m.group(0)),
        )

    # Boundary layers.
    for m in re.finditer(rf"exp\(-\(x/({NUM})\)\*\*2\)", text):
        occupied_spans.append(m.span())
        _add_unique(atoms, Atom("boundary", (("side", "left"), ("sigma", float(m.group(1)))), m.group(0)))
    for m in re.finditer(rf"exp\(-\(\(1-x\)/({NUM})\)\*\*2\)", text):
        occupied_spans.append(m.span())
        _add_unique(atoms, Atom("boundary", (("side", "right"), ("sigma", float(m.group(1)))), m.group(0)))

    # Rational terms.
    for m in re.finditer(rf"(?:{NUM})/\(1\+({NUM})\*\(x([+-])({NUM})\)\*\*2\)", text):
        occupied_spans.append(m.span())
        _add_unique(
            atoms,
            Atom("rational", (("width", float(m.group(1))), ("center", _center(m.group(2), m.group(3)))), m.group(0)),
        )

    # Logistic and tanh step atoms.  Tanh sharpness is mapped to equivalent
    # logistic sharpness by multiplying by 2.
    for m in re.finditer(rf"1/\(1\+exp\(-({NUM})\*\(x([+-])({NUM})\)\)\)", text):
        occupied_spans.append(m.span())
        _add_unique(
            atoms,
            Atom("step", (("center", _center(m.group(2), m.group(3))), ("sharpness", float(m.group(1)))), m.group(0)),
        )
    for m in re.finditer(rf"tanh\(({NUM})\*\(x([+-])({NUM})\)\)", text):
        occupied_spans.append(m.span())
        _add_unique(
            atoms,
            Atom(
                "step",
                (("center", _center(m.group(2), m.group(3))), ("sharpness", 2.0 * float(m.group(1)))),
                m.group(0),
            ),
        )

    # Square-root primitives.  Mask the left*right product first so the product
    # is not also counted as a standalone right-edge sqrt.
    sqrt_product = "sqrt(x+0.001)*sqrt(1-x+0.001)"
    sqrt_spans: list[tuple[int, int]] = []
    for m in re.finditer(re.escape(sqrt_product), text):
        sqrt_spans.append(m.span())
        occupied_spans.append(m.span())
        _add_unique(atoms, Atom("sqrt", (("kind", "both"),), sqrt_product))
    sqrt_text = _mask_spans(text, sqrt_spans)
    for m in re.finditer(re.escape("sqrt(x+0.001)"), sqrt_text):
        occupied_spans.append(m.span())
        _add_unique(atoms, Atom("sqrt", (("kind", "left"),), "sqrt(x+0.001)"))
    for m in re.finditer(re.escape("sqrt(1-x+0.001)"), sqrt_text):
        occupied_spans.append(m.span())
        _add_unique(atoms, Atom("sqrt", (("kind", "right"),), "sqrt(1-x+0.001)"))

    # Polynomial powers with explicit centers.
    poly_text = _mask_spans(text, occupied_spans)
    for m in re.finditer(rf"\(x([+-])({NUM})\)\*\*(\d+)", poly_text):
        _add_unique(
            atoms,
            Atom(
                "polynomial",
                (("center", _center(m.group(1), m.group(2))), ("power", float(m.group(3)))),
                m.group(0),
            ),
        )
    for m in re.finditer(rf"\(x([+-])({NUM})\)(?!\*)", poly_text):
        _add_unique(
            atoms,
            Atom("polynomial", (("center", _center(m.group(1), m.group(2))), ("power", 1.0)), m.group(0)),
        )
    for m in re.finditer(rf"(?<![A-Za-z0-9_])x\*\*(\d+)", poly_text):
        _add_unique(atoms, Atom("polynomial", (("center", 0.0), ("power", float(m.group(1)))), m.group(0)))

    return atoms


def atom_matches(true: Atom, pred: Atom) -> bool:
    if true.cls != pred.cls:
        return False
    t = true.key_params()
    p = pred.key_params()
    if true.cls == "trig":
        return t.get("fn") == p.get("fn") and abs(float(t["k"]) - float(p["k"])) <= 1e-9 and abs(float(t.get("phase", 0.0)) - float(p.get("phase", 0.0))) <= 0.15
    if true.cls == "nested_trig":
        return (
            t.get("outer_fn") == p.get("outer_fn")
            and t.get("inner_fn") == p.get("inner_fn")
            and abs(float(t["outer_k"]) - float(p["outer_k"])) <= 1e-9
            and abs(float(t["inner_k"]) - float(p["inner_k"])) <= 1e-9
            and abs(float(t["inner_amp"]) - float(p["inner_amp"])) <= 0.25
        )
    if true.cls == "chirp":
        if t.get("fn") != p.get("fn"):
            return False
        if "linear_k" in t:
            return (
                "linear_k" in p
                and abs(float(t["linear_k"]) - float(p["linear_k"])) <= 1e-9
                and abs(float(t["quadratic_q"]) - float(p["quadratic_q"])) <= 0.35
            )
        return "quadratic_k" in p and abs(float(t["quadratic_k"]) - float(p["quadratic_k"])) <= 1e-9
    if true.cls == "gaussian":
        return abs(float(t["center"]) - float(p["center"])) <= 0.06 and ratio_close(float(t["sigma"]), float(p["sigma"]), 1.75)
    if true.cls == "boundary":
        return t.get("side") == p.get("side") and ratio_close(float(t["sigma"]), float(p["sigma"]), 1.75)
    if true.cls == "rational":
        return abs(float(t["center"]) - float(p["center"])) <= 0.06 and ratio_close(float(t["width"]), float(p["width"]), 2.0)
    if true.cls == "step":
        return abs(float(t["center"]) - float(p["center"])) <= 0.06 and ratio_close(float(t["sharpness"]), float(p["sharpness"]), 2.0)
    if true.cls == "sqrt":
        return t.get("kind") == p.get("kind")
    if true.cls == "polynomial":
        return abs(float(t["power"]) - float(p["power"])) <= 1e-9 and abs(float(t["center"]) - float(p["center"])) <= 0.10
    return False


def ratio_close(a: float, b: float, factor: float) -> bool:
    if a == 0.0 or b == 0.0:
        return abs(a - b) <= 1e-12
    return max(abs(a), abs(b)) / min(abs(a), abs(b)) <= factor


def greedy_match(true_atoms: list[Atom], pred_atoms: list[Atom]) -> tuple[list[tuple[Atom, Atom]], list[Atom], list[Atom]]:
    matched: list[tuple[Atom, Atom]] = []
    used: set[int] = set()
    missing: list[Atom] = []
    for atom in true_atoms:
        found_idx: int | None = None
        for idx, pred in enumerate(pred_atoms):
            if idx in used:
                continue
            if atom_matches(atom, pred):
                found_idx = idx
                break
        if found_idx is None:
            missing.append(atom)
        else:
            used.add(found_idx)
            matched.append((atom, pred_atoms[found_idx]))
    unmatched_pred = [atom for idx, atom in enumerate(pred_atoms) if idx not in used]
    return matched, missing, unmatched_pred


def atom_to_json(atom: Atom) -> dict[str, Any]:
    return {"class": atom.cls, "params": dict(atom.params), "raw": atom.raw}


def compact_atom(atom: Atom) -> str:
    params = ",".join(f"{k}={v}" for k, v in atom.params)
    return f"{atom.cls}({params})"


def analyze(rows_path: Path, output_dir: Path) -> dict[str, Any]:
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    out_rows: list[dict[str, Any]] = []
    class_true_counts: Counter[str] = Counter()
    class_matched_counts: Counter[str] = Counter()
    family_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for row in rows:
        true_atoms = parse_atoms(str(row["true_f_expr"]))
        pred_atoms = parse_atoms(str(row["proposal_expr"]))
        matched, missing, unmatched_pred = greedy_match(true_atoms, pred_atoms)
        true_classes = {a.cls for a in true_atoms}
        pred_classes = {a.cls for a in pred_atoms}
        missing_classes = sorted(true_classes - pred_classes)
        extra_classes = sorted(pred_classes - true_classes)
        extra_atom_classes = sorted({a.cls for a in unmatched_pred})
        matched_classes = sorted({a.cls for a, _ in matched})
        for atom in true_atoms:
            class_true_counts[atom.cls] += 1
        for atom, _ in matched:
            class_matched_counts[atom.cls] += 1

        atom_recall = 1.0 if not true_atoms else len(matched) / len(true_atoms)
        symbol_class_recall = 1.0 if not true_classes else len(true_classes & pred_classes) / len(true_classes)
        all_symbol_classes_present = len(missing_classes) == 0
        all_parameters_matched = len(missing) == 0
        clean_exactish = all_parameters_matched and len(unmatched_pred) == 0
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
        family_counts[str(row.get("family") or "")][status] += 1

        out_rows.append(
            {
                "name": row["name"],
                "candidate_id": row["candidate_id"],
                "family": row.get("family"),
                "case_token": row.get("case_token"),
                "true_atom_count": len(true_atoms),
                "matched_atom_count": len(matched),
                "missing_atom_count": len(missing),
                "proposal_atom_count": len(pred_atoms),
                "extra_proposal_atom_count": len(unmatched_pred),
                "atom_parameter_recall": atom_recall,
                "true_symbol_classes": ",".join(sorted(true_classes)),
                "proposal_symbol_classes": ",".join(sorted(pred_classes)),
                "matched_symbol_classes": ",".join(matched_classes),
                "missing_symbol_classes": ",".join(missing_classes),
                "extra_symbol_classes": ",".join(extra_classes),
                "extra_proposal_atom_classes": ",".join(extra_atom_classes),
                "symbol_class_recall": symbol_class_recall,
                "all_symbol_classes_present": all_symbol_classes_present,
                "all_parameters_matched": all_parameters_matched,
                "clean_exactish_match": clean_exactish,
                "status": status,
                "missing_atoms": " ; ".join(compact_atom(atom) for atom in missing),
                "extra_proposal_atoms": " ; ".join(compact_atom(atom) for atom in unmatched_pred),
                "matched_atoms": " ; ".join(f"{compact_atom(t)} -> {compact_atom(p)}" for t, p in matched),
                "true_atoms_json": json.dumps([atom_to_json(atom) for atom in true_atoms], ensure_ascii=False, allow_nan=False),
                "proposal_atoms_json": json.dumps([atom_to_json(atom) for atom in pred_atoms], ensure_ascii=False, allow_nan=False),
                "true_f_expr": row["true_f_expr"],
                "proposal_expr": row["proposal_expr"],
            }
        )

    status_counts = Counter(str(row["status"]) for row in out_rows)
    extra_counts = sorted(int(row["extra_proposal_atom_count"]) for row in out_rows)
    extra_median = (
        extra_counts[len(extra_counts) // 2]
        if len(extra_counts) % 2 == 1
        else 0.5 * (extra_counts[len(extra_counts) // 2 - 1] + extra_counts[len(extra_counts) // 2])
    )
    result = {
        "source_rows": str(rows_path),
        "rows": len(out_rows),
        "tolerances": {
            "linear_amplitude_coefficients": "not compared; dictionary proposals can use different extra bases",
            "trig_frequency": "exact integer/floating equality",
            "trig_phase_abs": 0.15,
            "gaussian_center_abs": 0.06,
            "gaussian_sigma_ratio": 1.75,
            "boundary_sigma_ratio": 1.75,
            "rational_center_abs": 0.06,
            "rational_width_ratio": 2.0,
            "step_center_abs": 0.06,
            "step_sharpness_ratio": 2.0,
            "polynomial_center_abs": 0.10,
            "sqrt_kind": "exact",
        },
        "status_counts": dict(sorted(status_counts.items())),
        "all_symbol_classes_present": sum(1 for row in out_rows if row["all_symbol_classes_present"]),
        "all_parameters_matched": sum(1 for row in out_rows if row["all_parameters_matched"]),
        "clean_exactish_match": sum(1 for row in out_rows if row["clean_exactish_match"]),
        "rows_with_extra_proposal_atoms": sum(1 for row in out_rows if int(row["extra_proposal_atom_count"]) > 0),
        "extra_proposal_atoms_total": sum(extra_counts),
        "extra_proposal_atoms_median": extra_median,
        "atom_parameter_recall_eq_1": sum(1 for row in out_rows if float(row["atom_parameter_recall"]) >= 0.999),
        "atom_parameter_recall_ge_0_8": sum(1 for row in out_rows if float(row["atom_parameter_recall"]) >= 0.8),
        "atom_parameter_recall_ge_0_5": sum(1 for row in out_rows if float(row["atom_parameter_recall"]) >= 0.5),
        "symbol_class_recall_eq_1": sum(1 for row in out_rows if float(row["symbol_class_recall"]) >= 0.999),
        "symbol_class_recall_ge_0_8": sum(1 for row in out_rows if float(row["symbol_class_recall"]) >= 0.8),
        "symbol_class_recall_ge_0_5": sum(1 for row in out_rows if float(row["symbol_class_recall"]) >= 0.5),
        "by_atom_class": {
            cls: {
                "true": class_true_counts[cls],
                "matched": class_matched_counts[cls],
                "recall": class_matched_counts[cls] / max(1, class_true_counts[cls]),
            }
            for cls in sorted(class_true_counts)
        },
        "by_family": {family: dict(counter) for family, counter in sorted(family_counts.items())},
        "worst_rows": sorted(
            [
                {
                    "name": row["name"],
                    "family": row["family"],
                    "status": row["status"],
                    "atom_parameter_recall": row["atom_parameter_recall"],
                    "symbol_class_recall": row["symbol_class_recall"],
                    "missing_symbol_classes": row["missing_symbol_classes"],
                    "missing_atoms": row["missing_atoms"],
                }
                for row in out_rows
            ],
            key=lambda r: (float(r["atom_parameter_recall"]), float(r["symbol_class_recall"])),
        )[:30],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "heat_symbol_parameter_rows.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(out_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)
    (output_dir / "heat_symbol_parameter_rows.json").write_text(
        json.dumps(out_rows, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (output_dir / "heat_symbol_parameter_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    md = [
        "# Heat symbol/parameter match diagnostic",
        "",
        "This diagnostic ignores NMSE and correlation. It checks only whether the proposal expression contains matching primitive symbols and near-matching internal symbolic parameters.",
        "",
        "Linear amplitude coefficients are not scored here because the blind dictionary proposal often uses extra basis atoms; direct coefficient comparison is only meaningful after the symbolic basis is aligned.",
        "",
        "## Tolerances",
        "",
    ]
    md.extend(f"- {key}: `{value}`" for key, value in result["tolerances"].items())
    md.extend(
        [
            "",
            "## Summary",
            "",
            f"- Rows checked: {result['rows']}",
            f"- Status counts: `{result['status_counts']}`",
            f"- All true symbol classes present: {result['all_symbol_classes_present']} / {result['rows']}",
            f"- All true parameter atoms matched: {result['all_parameters_matched']} / {result['rows']}",
            f"- Clean exact-ish symbol+parameter match with no extra proposal atoms: {result['clean_exactish_match']} / {result['rows']}",
            f"- Rows with extra proposal atoms: {result['rows_with_extra_proposal_atoms']} / {result['rows']}",
            f"- Extra proposal atoms total: {result['extra_proposal_atoms_total']}",
            f"- Extra proposal atoms median per row: {result['extra_proposal_atoms_median']}",
            f"- Atom parameter recall = 1.0: {result['atom_parameter_recall_eq_1']} / {result['rows']}",
            f"- Atom parameter recall >= 0.8: {result['atom_parameter_recall_ge_0_8']} / {result['rows']}",
            f"- Atom parameter recall >= 0.5: {result['atom_parameter_recall_ge_0_5']} / {result['rows']}",
            f"- Symbol-class recall = 1.0: {result['symbol_class_recall_eq_1']} / {result['rows']}",
            f"- Symbol-class recall >= 0.8: {result['symbol_class_recall_ge_0_8']} / {result['rows']}",
            f"- Symbol-class recall >= 0.5: {result['symbol_class_recall_ge_0_5']} / {result['rows']}",
            "",
            "## By atom class",
            "",
            "| atom class | true atoms | matched atoms | recall |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for cls, payload in result["by_atom_class"].items():
        md.append(f"| {cls} | {payload['true']} | {payload['matched']} | {payload['recall']:.3f} |")
    md.extend(
        [
            "",
            "## By family",
            "",
            "| family | status counts |",
            "| --- | --- |",
        ]
    )
    for family, counter in result["by_family"].items():
        md.append(f"| {family} | `{counter}` |")
    md.extend(
        [
            "",
            "## Worst 30 rows",
            "",
            "| name | family | status | atom recall | symbol recall | missing symbol classes | missing atoms |",
            "| --- | --- | --- | ---: | ---: | --- | --- |",
        ]
    )
    for row in result["worst_rows"]:
        missing_atoms = str(row["missing_atoms"]).replace("|", "\\|")[:220]
        md.append(
            f"| {row['name']} | {row['family']} | {row['status']} | "
            f"{float(row['atom_parameter_recall']):.2f} | {float(row['symbol_class_recall']):.2f} | "
            f"{row['missing_symbol_classes']} | {missing_atoms} |"
        )
    md.extend(
        [
            "",
            "## Row-level files",
            "",
            "- `heat_symbol_parameter_rows.csv`: all row-level symbol/parameter matches and misses.",
            "- `heat_symbol_parameter_rows.json`: same content with parsed atom JSON.",
        ]
    )
    (output_dir / "003_HEAT_SYMBOL_PARAMETER_MATCH.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--rows",
        type=Path,
        default=Path(
            "experiments/03_strict_v3_diverse_3000_template_benchmark/002_heat_symbol_structure_diagnostic/heat_symbol_structure_rows.json"
        ),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/03_strict_v3_diverse_3000_template_benchmark/003_heat_symbol_parameter_match"),
    )
    args = ap.parse_args()
    result = analyze(args.rows, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
