#!/usr/bin/env python3
"""Create an efficient ID/OOD-separated CSV view for accepted wave benchmarks.

This does not duplicate the large raw CSV payload by default. It creates
symlinks under data/benchmarks/wave/raw/{id,ood}/ and compact manifests.
Use --copy if a physical-copy export is needed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path


def same_resolved_file(src: Path, dst: Path) -> bool:
    try:
        return src.exists() and dst.exists() and src.resolve() == dst.resolve()
    except OSError:
        return False


def rel_link(src: Path, dst: Path, copy: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Idempotency for the cleaned layout: data/2D/<problem>.csv may already be
    # a compatibility symlink back to data/benchmarks/wave/raw/{id,ood}.
    # In that case src.resolve() == dst.resolve(), and replacing dst would
    # destroy the canonical payload.
    if same_resolved_file(src, dst):
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(os.path.relpath(src, dst.parent))


def main() -> None:
    ap = argparse.ArgumentParser(description="Organize accepted wave benchmark CSVs by ID/OOD split")
    ap.add_argument("--accepted", default="data/benchmarks/wave/accepted.json")
    ap.add_argument("--out", default="data/benchmarks/wave")
    ap.add_argument("--copy", action="store_true", help="copy CSVs instead of symlinking")
    args = ap.parse_args()

    accepted_path = Path(args.accepted)
    out = Path(args.out)
    accepted = json.loads(accepted_path.read_text(encoding="utf-8"))["accepted"]

    id_dir = out / "raw" / "id"
    ood_dir = out / "raw" / "ood"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    wave_errors = []
    missing = []
    for rec in accepted:
        problem = rec["problem"]
        meta_path = Path("data/json") / f"{problem}.json"
        id_src = Path("data/2D") / f"{problem}.csv"
        ood_src = Path("data/2D") / f"{problem}_ood.csv"
        sr_dir = Path("data/sr") / problem
        for p in (meta_path, id_src, ood_src, sr_dir / f"{problem}_train.csv", sr_dir / f"{problem}_test_ood.csv"):
            if not p.exists():
                missing.append(str(p))
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        eq = " ".join((meta.get("equation") or {}).get("python", []))
        cat = str(meta.get("category", ""))
        if "u_tt" not in eq or "wave" not in cat.lower():
            wave_errors.append({"problem": problem, "category": cat, "equation": eq})

        id_dst = id_dir / f"{problem}.csv"
        ood_dst = ood_dir / f"{problem}_ood.csv"
        if id_src.exists():
            rel_link(id_src, id_dst, copy=args.copy)
        if ood_src.exists():
            rel_link(ood_src, ood_dst, copy=args.copy)

        rows.append({
            "problem": problem,
            "candidate_id": rec["candidate_id"],
            "family": rec["family"],
            "difficulty": rec["difficulty"],
            "g": rec["g"],
            "equation_kind": "wave",
            "equation": eq,
            "id_csv": str(id_dst),
            "ood_csv": str(ood_dst),
            "metadata_json": str(meta_path),
            "sr_dir": str(sr_dir),
            "recovery_rms_id": rec["diagnostics"]["recovery_rms_id"],
            "recovery_rel_id": rec["diagnostics"]["recovery_rel_id"],
            "recovery_rms_ood": rec["diagnostics"]["recovery_rms_ood"],
            "recovery_rel_ood": rec["diagnostics"]["recovery_rel_ood"],
            "u_max_abs": rec["diagnostics"]["u_max_abs"],
            "g_avg_abs_err_id": rec["diagnostics"]["g_avg_abs_err_id"],
        })

    manifest_csv = out / "manifest.csv"
    fields = list(rows[0].keys()) if rows else []
    with manifest_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    split_csv = out / "splits.csv"
    with split_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["problem", "split", "csv", "metadata_json", "sr_dir"])
        for r in rows:
            w.writerow([r["problem"], "id", r["id_csv"], r["metadata_json"], r["sr_dir"]])
            w.writerow([r["problem"], "ood", r["ood_csv"], r["metadata_json"], r["sr_dir"]])

    summary = {
        "description": "Efficient ID/OOD-separated CSV view of accepted forced 1D wave PDE benchmarks.",
        "storage_mode": "copy" if args.copy else "symlink",
        "accepted_count": len(rows),
        "split_rows": len(rows) * 2,
        "id_dir": str(id_dir),
        "ood_dir": str(ood_dir),
        "manifest_csv": str(manifest_csv),
        "splits_csv": str(split_csv),
        "wave_pde_verified": not wave_errors,
        "wave_errors": wave_errors,
        "missing": missing,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
