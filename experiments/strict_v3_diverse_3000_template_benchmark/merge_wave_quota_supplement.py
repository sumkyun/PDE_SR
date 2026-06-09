#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gen_data.generate_strict_benchmarks as gb

ROOT = Path("data/benchmarks/strict_v3_diverse_300x2")
WAVE = ROOT / "wave"
SUPP = ROOT / "wave_supplement_quota_replay_runtime"
CANDIDATES = ROOT / "f_candidates_wave_disjoint_after_heat.json"


def copy_tree_files(src: Path, dst: Path) -> None:
    for path in src.rglob("*"):
        if path.is_dir():
            continue
        rel = path.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)


def final_shape_similarity_summary(
    rows: list[dict],
    *,
    xs: np.ndarray,
    threshold: float,
) -> dict:
    """Recompute the final pairwise forcing-shape similarity from expressions."""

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


def div_summary(rows: list[dict], *, xs: np.ndarray, threshold: float) -> dict:
    counts = {axis: Counter() for axis in ["grammar", "shape", "effect", "case"]}
    source_max_sim = []
    replay = 0
    for row in rows:
        div = row.get("diversity") if isinstance(row.get("diversity"), dict) else {}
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
        "note": "Final wave uses 267 strict-quota accepts plus 33 candidates that passed effect/numeric/shape gates but were replayed after quota cap relaxation.",
    }


def main() -> None:
    official = json.load((WAVE / "accepted.json").open())
    supp = json.load((SUPP / "accepted.json").open())
    if len(supp) != 33:
        raise SystemExit(f"unexpected supplement count supp={len(supp)}")
    supp_ids = {str(r["candidate_id"]) for r in supp}
    official_ids = [str(r["candidate_id"]) for r in official]
    if len(official) == 267:
        merge_inputs = official + supp
        should_copy_supplement = True
    elif len(official) == 300 and supp_ids.issubset(set(official_ids)):
        merge_inputs = official
        should_copy_supplement = False
    else:
        raise SystemExit(f"unexpected counts official={len(official)} supp={len(supp)}")
    ids = [r["candidate_id"] for r in merge_inputs]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate candidate_id in final wave")
    accepted = sorted(merge_inputs, key=lambda r: r["name"])

    sys.argv = [
        "merge_wave_quota_supplement.py",
        "--equation", "wave",
        "--strict-version", "strict_v3_diverse",
        "--candidate-json", str(CANDIDATES),
        "--data-root", str(WAVE),
        "--candidate-count", "2700",
        "--target-count", "300",
        "--start-index", "1",
        "--seed", "20260609",
        "--f-scale-schedule", "1,2,4,8,16",
        "--preprocess",
        "--diversity-quota-multiplier", "2.5",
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

    if should_copy_supplement:
        copy_tree_files(SUPP / "json", WAVE / "json")
        copy_tree_files(SUPP / "2D", WAVE / "2D")
        copy_tree_files(SUPP / "sr", WAVE / "sr")
    rejected_original = json.load((WAVE / "rejected.json").open())
    accepted_ids = set(ids)
    rejected = [r for r in rejected_original if r.get("candidate_id") not in accepted_ids]
    json.dump(gb.json_safe(accepted), (WAVE / "accepted.json").open("w"), ensure_ascii=False, indent=2, allow_nan=False)
    json.dump(gb.json_safe(rejected), (WAVE / "rejected.json").open("w"), ensure_ascii=False, indent=2, allow_nan=False)
    gb.write_manifest_csv(WAVE / "manifest.csv", accepted)
    gb.write_splits_csv(WAVE / "splits.csv", accepted)

    raw = json.load(CANDIDATES.open())
    summary = gb.build_summary(
        args=args,
        candidate_json=CANDIDATES,
        candidate_metadata={**raw.get("metadata", {}), "official_wave_merge": "267 strict-quota + 33 quota-relaxed replay"},
        policy=policy,
        accepted=accepted,
        rejected=rejected,
        diversity_state=None,
    )
    summary["diversity_summary"] = final_diversity_summary
    summary["construction"] = {
        "primary_run_accepted": 267,
        "quota_relaxed_replay_accepted": 33,
        "effect_numeric_shape_gates_weakened": False,
        "quota_cap_relaxed_for_supplement": True,
        "quota_relaxation_policy": "only quota cap rejects are replayed; all f=0 effect, numeric stability, and final pairwise shape-similarity gates remain hard",
        "supplement_root": str(SUPP),
    }
    json.dump(gb.json_safe(summary), (WAVE / "summary.json").open("w"), ensure_ascii=False, indent=2, allow_nan=False)
    print(f"[done] final wave accepted={len(accepted)} rejected={len(rejected)} json_files={len(list((WAVE/'json').glob('*.json')))}")
    print(f"shape_similarity_gate_verified={summary['diversity_summary']['shape_similarity_gate_verified']} max_shape_similarity={summary['diversity_summary']['max_shape_similarity']}")


if __name__ == "__main__":
    main()
