#!/usr/bin/env python3
"""Create the wave candidate cache after excluding accepted heat survivors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def accepted_candidate_ids(summary_path: Path) -> set[str]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = summary.get("accepted")
    if not isinstance(rows, list):
        raise ValueError(f"{summary_path}: summary.accepted must be a list")
    ids = {str(row["candidate_id"]) for row in rows if isinstance(row, dict) and row.get("candidate_id")}
    if len(ids) != len(rows):
        raise ValueError(f"{summary_path}: accepted rows contain missing/duplicate candidate_id values")
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/benchmarks/strict_v3_diverse_300x2/f_candidates.json")
    ap.add_argument("--exclude-summary", default="data/benchmarks/strict_v3_diverse_300x2/heat/summary.json")
    ap.add_argument("--out", default="data/benchmarks/strict_v3_diverse_300x2/f_candidates_wave_disjoint_after_heat.json")
    args = ap.parse_args()

    source = Path(args.source)
    exclude_summary = Path(args.exclude_summary)
    out = Path(args.out)
    raw = json.loads(source.read_text(encoding="utf-8"))
    candidates = raw.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError(f"{source}: candidates must be a list")

    excluded = accepted_candidate_ids(exclude_summary)
    remaining = [row for row in candidates if str(row.get("id") or row.get("candidate_id")) not in excluded]
    if len(remaining) + len(excluded) != len(candidates):
        raise ValueError("candidate id mismatch while excluding heat survivors")

    metadata = dict(raw.get("metadata") or {})
    metadata["disjoint_filter"] = {
        "source_candidate_json": str(source),
        "excluded_summary": str(exclude_summary),
        "excluded_equation": "heat",
        "excluded_candidate_count": len(excluded),
        "remaining_candidate_count": len(remaining),
        "reason": "enforce at-most-one survivor per symbolic skeleton across heat+wave official corpus",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"metadata": metadata, "candidates": remaining}, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[done] source={len(candidates)} excluded={len(excluded)} remaining={len(remaining)} out={out}")


if __name__ == "__main__":
    main()
