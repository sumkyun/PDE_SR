#!/usr/bin/env python3
"""Verify strict counterfactual benchmark outputs without running generation.

This script is intentionally stdlib-only and read-only for repository data. It
checks the post-generation evidence required by the strict meaningful-forcing
plan:

* strict versioned roots exist for heat and/or wave;
* accepted records/manifests include f_scale and strict effect metrics;
* accepted records satisfy configured effect thresholds;
* summary counts are internally consistent and include no-overwrite metadata;
* protected legacy corpus paths are unchanged relative to a captured status file
  or current git status is clean for those paths;
* LLM experiment/runner paths are unchanged unless explicitly allowed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

DEFAULT_EFFECT_THRESHOLDS = {
    "effect_rel_id": 0.30,
    "effect_rel_ood": 0.30,
    "effect_rel_late_ood": 0.25,
}

PROTECTED_CORPUS_PATHS = (
    "data/benchmarks/strict_v1",
    "data/benchmarks/wave",
    "data/json",
    "data/2D",
    "data/sr",
)

LLM_TOUCH_PATHS = (
    "experiments",
    "main.py",
    "prompt.py",
    "with_structured_output.py",
)

SUMMARY_NAMES = ("summary.json",)
ACCEPTED_NAMES = ("accepted.json", "manifest.json", "manifest.csv")


class VerificationError(AssertionError):
    """Raised for a verification failure."""


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def read_csv_records(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def as_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [r for r in value if isinstance(r, dict)]
    if isinstance(value, dict):
        for key in ("accepted", "records", "rows", "problems", "cases"):
            rows = value.get(key)
            if isinstance(rows, list):
                return [r for r in rows if isinstance(r, dict)]
        return [value]
    return []


def parse_float(record: dict[str, Any], key: str) -> float:
    if key not in record:
        label = record.get("id") or record.get("problem_id") or "<unknown>"
        raise VerificationError(f"missing required field {key!r} in record {label}")
    try:
        value = float(record[key])
    except (TypeError, ValueError) as exc:
        raise VerificationError(f"field {key!r} is not numeric: {record[key]!r}") from exc
    if not math.isfinite(value):
        raise VerificationError(f"field {key!r} is not finite: {record[key]!r}")
    return value


def find_first(root: Path, names: Iterable[str]) -> Path | None:
    for name in names:
        candidate = root / name
        if candidate.exists():
            return candidate
    return None


def load_accepted_records(root: Path) -> tuple[Path, list[dict[str, Any]]]:
    path = find_first(root, ACCEPTED_NAMES)
    if path is None:
        expected = ", ".join(ACCEPTED_NAMES)
        raise VerificationError(f"{root}: missing accepted/manifest file ({expected})")
    if path.suffix == ".csv":
        records = read_csv_records(path)
    else:
        records = as_records(load_json(path))
    if not records:
        raise VerificationError(f"{path}: no accepted records found")
    return path, records


def _close_enough(a: object, b: float) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        return False


def verify_summary(
    root: Path,
    family: str,
    accepted_count: int,
    *,
    strict_version: str,
    thresholds: dict[str, float],
    expected_target_count: int | None,
    min_candidate_budget: int | None,
) -> list[str]:
    summary_path = find_first(root, SUMMARY_NAMES)
    if summary_path is None:
        raise VerificationError(f"{root}: missing summary.json")
    summary = load_json(summary_path)
    if not isinstance(summary, dict):
        raise VerificationError(f"{summary_path}: summary must be a JSON object")

    equation = summary.get("equation_kind") or summary.get("equation") or summary.get("family")
    if equation is not None and str(equation).lower() != family:
        raise VerificationError(f"{summary_path}: expected family {family!r}, found {equation!r}")

    reported_count = summary.get("accepted_count")
    if reported_count is not None and int(reported_count) != accepted_count:
        raise VerificationError(
            f"{summary_path}: accepted_count={reported_count} "
            f"does not match records={accepted_count}"
        )

    evidence_fields = ("effect_gate_verified", "no_overwrite_root", "version", "data_root")
    present = [field for field in evidence_fields if field in summary]
    if "effect_gate_verified" in summary:
        gate_verified = summary["effect_gate_verified"]
        if not (gate_verified is True or gate_verified == 1):
            raise VerificationError(
                f"{summary_path}: effect_gate_verified is present but not true"
            )
    reported_version = summary.get("strict_version") or summary.get("version")
    if reported_version is not None and str(reported_version) != strict_version:
        raise VerificationError(
            f"{summary_path}: strict_version={reported_version!r} does not match {strict_version!r}"
        )
    if expected_target_count is not None:
        target_count = summary.get("target_count")
        if target_count is None or int(target_count) != int(expected_target_count):
            raise VerificationError(
                f"{summary_path}: target_count={target_count!r} does not match expected "
                f"{expected_target_count}"
            )
    if min_candidate_budget is not None:
        candidate_budget = summary.get("candidate_budget")
        if candidate_budget is None:
            config = summary.get("config") if isinstance(summary.get("config"), dict) else {}
            candidate_budget = config.get("candidate_count")
        if candidate_budget is None or int(candidate_budget) < int(min_candidate_budget):
            raise VerificationError(
                f"{summary_path}: candidate_budget={candidate_budget!r} below {min_candidate_budget}"
            )
    if strict_version == "strict_v2":
        policy = summary.get("strict_gate_policy")
        if not isinstance(policy, dict):
            raise VerificationError(f"{summary_path}: strict_v2 summary missing strict_gate_policy")
        policy_family = str(policy.get("equation_kind") or "").lower()
        if policy_family and policy_family != family:
            raise VerificationError(
                f"{summary_path}: strict_gate_policy family {policy_family!r} != {family!r}"
            )
        policy_thresholds = policy.get("thresholds")
        if not isinstance(policy_thresholds, dict):
            raise VerificationError(f"{summary_path}: strict_gate_policy missing thresholds object")
        for key, threshold in thresholds.items():
            if not _close_enough(policy_thresholds.get(key), threshold):
                raise VerificationError(
                    f"{summary_path}: policy threshold {key}={policy_thresholds.get(key)!r} "
                    f"does not match {threshold}"
                )
        candidate_meta = summary.get("candidate_metadata")
        if not isinstance(candidate_meta, dict):
            raise VerificationError(f"{summary_path}: strict_v2 summary missing candidate_metadata")
        if candidate_meta.get("llm_reruns") not in {False, 0}:
            raise VerificationError(f"{summary_path}: strict_v2 candidate metadata must record llm_reruns=false")
    if not any(field in summary for field in ("no_overwrite_root", "version", "data_root")):
        raise VerificationError(
            f"{summary_path}: missing no-overwrite/version evidence field; "
            "expected one of no_overwrite_root/version/data_root"
        )
    present_fields = ",".join(present) or "<none>"
    return [f"summary={summary_path}", f"summary_evidence_fields={present_fields}"]


def verify_records(
    root: Path,
    family: str,
    thresholds: dict[str, float],
    *,
    strict_version: str,
    expected_target_count: int | None,
    min_candidate_budget: int | None,
) -> list[str]:
    accepted_path, records = load_accepted_records(root)
    failures: list[str] = []
    scale_values: list[float] = []
    for idx, record in enumerate(records):
        label = str(record.get("id") or record.get("problem_id") or record.get("name") or idx)
        record_family = (
            record.get("family")
            or record.get("equation_kind")
            or record.get("equation")
        )
        if record_family is not None and str(record_family).lower() != family:
            failures.append(f"{label}: expected family {family!r}, found {record_family!r}")
        scale_values.append(parse_float(record, "f_scale"))
        for key, threshold in thresholds.items():
            value = parse_float(record, key)
            if value < threshold:
                failures.append(f"{label}: {key}={value:.6g} below threshold {threshold:.6g}")
        if "original_f_expr" not in record and "f_expr" not in record:
            failures.append(f"{label}: missing original_f_expr/f_expr")
    if failures:
        failure_text = "\n  ".join(failures)
        raise VerificationError(
            f"{accepted_path}: record verification failed:\n  {failure_text}"
        )

    notes = verify_summary(
        root,
        family,
        len(records),
        strict_version=strict_version,
        thresholds=thresholds,
        expected_target_count=expected_target_count,
        min_candidate_budget=min_candidate_budget,
    )
    notes.extend(
        [
            f"accepted_file={accepted_path}",
            f"accepted_count={len(records)}",
            f"f_scale_min={min(scale_values):.6g}",
            f"f_scale_max={max(scale_values):.6g}",
        ]
    )
    return notes


def git_status(paths: Iterable[str]) -> list[str]:
    cmd = ["git", "status", "--short", "--", *paths]
    result = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise VerificationError(f"git status failed: {result.stderr.strip()}")
    return [line.rstrip() for line in result.stdout.splitlines() if line.strip()]


def read_status_file(path: Path) -> list[str]:
    return [line.rstrip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_git_unchanged(
    paths: Iterable[str], *, before_status: Path | None, label: str
) -> list[str]:
    current = git_status(paths)
    if before_status is not None:
        before = read_status_file(before_status)
        if before != current:
            raise VerificationError(
                f"{label}: git status changed relative to {before_status}:\n"
                f"before={before!r}\nafter={current!r}"
            )
        return [f"{label}=unchanged_vs:{before_status}"]
    if current:
        raise VerificationError(f"{label}: protected paths have git changes: {current!r}")
    return [f"{label}=clean"]


def parse_thresholds(args: argparse.Namespace, family: str) -> dict[str, float]:
    late = args.min_effect_rel_late_ood
    if late is None:
        late = 0.30 if args.strict_version == "strict_v2" and family == "heat" else 0.25
    final = args.min_effect_final_rel_ood
    if final is None and args.strict_version == "strict_v2" and family == "heat":
        final = 0.30
    thresholds = {
        "effect_rel_id": args.min_effect_rel_id,
        "effect_rel_ood": args.min_effect_rel_ood,
        "effect_rel_late_ood": late,
    }
    if final is not None:
        thresholds["effect_final_rel_ood"] = float(final)
    return thresholds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/benchmarks/strict_v1"),
        help="Strict benchmark root containing heat/ and/or wave/ subdirectories.",
    )
    parser.add_argument("--strict-version", default="strict_v1")
    parser.add_argument(
        "--family",
        choices=("heat", "wave"),
        action="append",
        help=(
            "Family to verify. Can be repeated. Defaults to every existing "
            "heat/wave root under --root."
        ),
    )
    parser.add_argument(
        "--min-effect-rel-id",
        type=float,
        default=DEFAULT_EFFECT_THRESHOLDS["effect_rel_id"],
    )
    parser.add_argument(
        "--min-effect-rel-ood",
        type=float,
        default=DEFAULT_EFFECT_THRESHOLDS["effect_rel_ood"],
    )
    parser.add_argument(
        "--min-effect-rel-late-ood",
        type=float,
        default=None,
    )
    parser.add_argument("--min-effect-final-rel-ood", type=float, default=None)
    parser.add_argument(
        "--expected-target-count",
        type=int,
        default=None,
        help="Require summary target_count to equal this value; accepted underfill is still allowed.",
    )
    parser.add_argument(
        "--min-candidate-budget",
        type=int,
        default=None,
        help="Require summary candidate_budget/config candidate_count to be at least this value.",
    )
    parser.add_argument(
        "--before-status",
        type=Path,
        help=(
            "Optional file captured by git status --short for protected "
            "legacy corpus paths before generation."
        ),
    )
    parser.add_argument(
        "--skip-git-checks",
        action="store_true",
        help="Skip protected corpus and LLM-touch git status checks.",
    )
    parser.add_argument(
        "--allow-llm-touch",
        action="store_true",
        help="Do not fail when LLM experiment/runner paths have git changes.",
    )
    return parser


def existing_families(root: Path, requested: list[str] | None) -> list[str]:
    if requested:
        return requested
    families = [family for family in ("heat", "wave") if (root / family).exists()]
    if not families:
        raise VerificationError(f"{root}: no heat/ or wave/ strict output roots found")
    return families


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    notes: list[str] = []

    if not args.root.exists():
        raise VerificationError(f"strict root does not exist: {args.root}")

    for family in existing_families(args.root, args.family):
        family_root = args.root / family
        if not family_root.exists():
            raise VerificationError(f"missing strict family root: {family_root}")
        thresholds = parse_thresholds(args, family)
        family_notes = verify_records(
            family_root,
            family,
            thresholds,
            strict_version=args.strict_version,
            expected_target_count=args.expected_target_count,
            min_candidate_budget=args.min_candidate_budget,
        )
        notes.append(f"PASS family={family}")
        notes.extend(f"  {note}" for note in family_notes)

    if not args.skip_git_checks:
        notes.extend(
            verify_git_unchanged(
                PROTECTED_CORPUS_PATHS,
                before_status=args.before_status,
                label="protected_corpus_paths",
            )
        )
        if not args.allow_llm_touch:
            notes.extend(
                verify_git_unchanged(
                    LLM_TOUCH_PATHS,
                    before_status=None,
                    label="llm_touch_paths",
                )
            )

    print("STRICT_BENCHMARK_VERIFICATION_PASS")
    for note in notes:
        print(note)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except VerificationError as exc:
        print(f"STRICT_BENCHMARK_VERIFICATION_FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
