#!/usr/bin/env python3
"""Merge the g(t) wave primary run with a quota-relaxed replay supplement."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gen_data.generate_strict_benchmarks as gb


def copy_tree_files(src: Path, dst: Path) -> None:
    for path in src.rglob("*"):
        if path.is_dir():
            continue
        rel = path.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)


def remove_orphan_outputs(root: Path, accepted_names: set[str]) -> int:
    removed = 0
    json_dir = root / "json"
    if json_dir.exists():
        for path in json_dir.glob("*.json"):
            if path.stem not in accepted_names:
                path.unlink()
                removed += 1
    grid_dir = root / "2D"
    if grid_dir.exists():
        for path in grid_dir.glob("*.csv"):
            stem = path.stem[:-4] if path.stem.endswith("_ood") else path.stem
            if stem not in accepted_names:
                path.unlink()
                removed += 1
    sr_dir = root / "sr"
    if sr_dir.exists():
        for path in sr_dir.iterdir():
            if path.is_dir() and path.name not in accepted_names:
                shutil.rmtree(path)
                removed += 1
    return removed


def final_shape_similarity_summary(
    rows: list[dict[str, Any]],
    *,
    xs: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    vectors: list[np.ndarray] = []
    labels: list[str] = []
    for row in rows:
        expr = str(row.get("original_f_expr") or "")
        if not expr:
            raise ValueError(f"accepted row {row.get('name') or row.get('candidate_id')} has no original_f_expr")
        vectors.append(gb.forcing_shape_vector(expr, xs))
        labels.append(str(row.get("name") or row.get("candidate_id") or len(labels)))

    max_similarity = 0.0
    pair: tuple[str, str] | None = None
    for i, left in enumerate(vectors):
        for j in range(i + 1, len(vectors)):
            similarity = abs(float(np.dot(left, vectors[j])))
            if similarity > max_similarity:
                max_similarity = similarity
                pair = (labels[i], labels[j])

    return {
        "max_shape_similarity": max_similarity,
        "most_similar_pair": list(pair) if pair is not None else None,
        "shape_similarity_threshold": float(threshold),
        "shape_similarity_gate_verified": max_similarity < float(threshold),
        "recomputed_from_original_f_expr": True,
    }


def div_summary(rows: list[dict[str, Any]], *, xs: np.ndarray, threshold: float) -> dict[str, Any]:
    counts = {axis: Counter() for axis in ["grammar", "shape", "effect", "case"]}
    source_max_sim: list[float] = []
    replay = 0
    for row in rows:
        raw_div = row.get("diversity")
        div: dict[str, Any] = raw_div if isinstance(raw_div, dict) else {}
        if div.get("quota_relaxed_replay"):
            replay += 1
        if div.get("grammar_bucket"):
            counts["grammar"][str(div["grammar_bucket"])] += 1
        if div.get("shape_bucket"):
            counts["shape"][str(div["shape_bucket"])] += 1
        if div.get("pde_effect_bucket"):
            counts["effect"][str(div["pde_effect_bucket"])] += 1
        if div.get("case_bucket"):
            counts["case"][str(div["case_bucket"])] += 1
        if div.get("max_shape_similarity") is not None:
            source_max_sim.append(float(div["max_shape_similarity"]))
    shape_summary = final_shape_similarity_summary(rows, xs=xs, threshold=threshold)
    return {
        "counts": {k: dict(sorted(v.items())) for k, v in counts.items()},
        "quota_relaxed_replay_count": replay,
        "source_metadata_max_shape_similarity": max(source_max_sim) if source_max_sim else None,
        **shape_summary,
        "note": (
            "Final g(t) wave uses strict-quota primary accepts plus quota-relaxed replay "
            "candidates that passed f=0 effect, numeric, PDE recovery, boundary, f-u, "
            "and pairwise shape gates."
        ),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/benchmarks/strict_v3_diverse_g_time_300x2")
    ap.add_argument("--wave", default=None)
    ap.add_argument("--supplement", default=None)
    ap.add_argument("--candidate-json", default=None)
    ap.add_argument("--target-final", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20260609)
    return ap.parse_args()


def main() -> None:
    cli = parse_args()
    root = Path(cli.root)
    wave = Path(cli.wave) if cli.wave else root / "wave"
    supplement = Path(cli.supplement) if cli.supplement else root / "wave_supplement_quota_replay_runtime"
    candidate_json = (
        Path(cli.candidate_json)
        if cli.candidate_json
        else root / "f_candidates_wave_disjoint_after_heat_6000.json"
    )

    official = json.loads((wave / "accepted.json").read_text(encoding="utf-8"))
    supp = json.loads((supplement / "accepted.json").read_text(encoding="utf-8"))
    needed = int(cli.target_final) - len(official)
    if needed <= 0:
        raise SystemExit(f"official already has target count: {len(official)}")
    if len(supp) != needed:
        raise SystemExit(f"unexpected supplement count: supp={len(supp)} needed={needed}")
    ids = [str(r["candidate_id"]) for r in official + supp]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate candidate_id in final wave merge")

    accepted = sorted(official + supp, key=lambda r: str(r["name"]))
    accepted_ids = {str(r["candidate_id"]) for r in accepted}
    rejected_original = json.loads((wave / "rejected.json").read_text(encoding="utf-8"))
    rejected = [r for r in rejected_original if str(r.get("candidate_id")) not in accepted_ids]

    sys.argv = [
        "merge_g_time_wave_quota_supplement.py",
        "--equation",
        "wave",
        "--strict-version",
        "strict_v3_diverse",
        "--candidate-json",
        str(candidate_json),
        "--data-root",
        str(wave),
        "--prefix",
        "WSTRICTV3DGT",
        "--candidate-count",
        "5700",
        "--target-count",
        str(cli.target_final),
        "--start-index",
        "1",
        "--seed",
        str(cli.seed),
        "--f-scale-schedule",
        "1,2,4,8,16",
        "--boundary-g-mode",
        "time_fourier",
        "--preprocess",
        "--diversity-quota-multiplier",
        "2.5",
    ]
    args = gb.parse_args()
    policy = gb.strict_gate_policy(
        equation_kind=args.equation,
        strict_version=args.strict_version,
        min_effect_rel_id=args.min_effect_rel_id,
        min_effect_rel_ood=args.min_effect_rel_ood,
        min_effect_rel_late_ood=args.min_effect_rel_late_ood,
        min_effect_final_rel_ood=args.min_effect_final_rel_ood,
    )
    xs = np.linspace(0.0, args.length, args.nx)
    final_diversity_summary = div_summary(
        accepted,
        xs=xs,
        threshold=float(args.shape_similarity_threshold),
    )
    if not final_diversity_summary["shape_similarity_gate_verified"]:
        raise SystemExit(
            "final wave shape-similarity gate failed: "
            f"max={final_diversity_summary['max_shape_similarity']} "
            f"pair={final_diversity_summary['most_similar_pair']}"
        )

    copy_tree_files(supplement / "json", wave / "json")
    copy_tree_files(supplement / "2D", wave / "2D")
    copy_tree_files(supplement / "sr", wave / "sr")
    removed_orphans = remove_orphan_outputs(wave, {str(r["name"]) for r in accepted})

    (wave / "accepted.json").write_text(
        json.dumps(gb.json_safe(accepted), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (wave / "rejected.json").write_text(
        json.dumps(gb.json_safe(rejected), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    gb.write_manifest_csv(wave / "manifest.csv", accepted)
    gb.write_splits_csv(wave / "splits.csv", accepted)

    raw = json.loads(candidate_json.read_text(encoding="utf-8"))
    summary = gb.build_summary(
        args=args,
        candidate_json=candidate_json,
        candidate_metadata={
            **dict(raw.get("metadata", {})),
            "official_wave_merge": f"{len(official)} strict-quota + {len(supp)} quota-relaxed replay",
        },
        policy=policy,
        accepted=accepted,
        rejected=rejected,
        diversity_state=None,
    )
    summary["diversity_summary"] = final_diversity_summary
    summary["construction"] = {
        "primary_run_accepted": len(official),
        "quota_relaxed_replay_accepted": len(supp),
        "effect_numeric_boundary_f_u_gates_weakened": False,
        "quota_cap_relaxed_for_supplement": True,
        "quota_relaxation_policy": (
            "only quota cap rejects are replayed; all f=0 effect, numeric stability, "
            "PDE recovery, Robin boundary, f-u anti-copy, and final pairwise shape gates remain hard"
        ),
        "supplement_root": str(supplement),
        "orphan_outputs_removed": removed_orphans,
    }
    (wave / "summary.json").write_text(
        json.dumps(gb.json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(
        f"[done] final wave accepted={len(accepted)} rejected={len(rejected)} "
        f"json_files={len(list((wave / 'json').glob('*.json')))}"
    )
    print(
        "shape_similarity_gate_verified="
        f"{summary['diversity_summary']['shape_similarity_gate_verified']} "
        f"max_shape_similarity={summary['diversity_summary']['max_shape_similarity']}"
    )


if __name__ == "__main__":
    main()
