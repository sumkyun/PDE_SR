#!/usr/bin/env python3
"""Replay g(t) wave candidates that passed strict gates but failed quota caps.

This repair utility is intentionally narrow:

- input rows must come from ``reason in {quota_shape_full, quota_effect_full}``;
- runtime seed, IC, Robin ``g(t)``, and accepted f-scale are replayed;
- f=0 counterfactual, numerical stability, PDE recovery, boundary, and f-u
  anti-copy gates are re-evaluated by ``attempt_case``;
- only the diversity quota cap is relaxed for the supplement.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gen_data.generate_strict_benchmarks as gb

REASONS = {"quota_shape_full", "quota_effect_full"}


def load_candidate_map(path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    candidates = raw.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError(f"{path}: candidates must be a list")
    return {str(row["id"]): row for row in candidates if isinstance(row, dict) and row.get("id")}


def used_candidate_ids(official: Path) -> set[str]:
    used: set[str] = set()
    folder = official / "json"
    if not folder.exists():
        return used
    for path in folder.glob("*.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        used.add(str(meta["generation"]["candidate_id"]))
    return used


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/benchmarks/strict_v3_diverse_g_time_300x2")
    ap.add_argument("--official", default=None)
    ap.add_argument("--candidate-json", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--target-final", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20260609)
    return ap.parse_args()


def main() -> None:
    cli = parse_args()
    root = Path(cli.root)
    official = Path(cli.official) if cli.official else root / "wave"
    candidate_json = (
        Path(cli.candidate_json)
        if cli.candidate_json
        else root / "f_candidates_wave_disjoint_after_heat_6000.json"
    )
    out = Path(cli.out) if cli.out else root / "wave_supplement_quota_replay_runtime"

    official_accepted = json.loads((official / "accepted.json").read_text(encoding="utf-8"))
    target = int(cli.target_final) - len(official_accepted)
    if target <= 0:
        raise SystemExit(f"nothing to replay: official accepted={len(official_accepted)}")
    start_index = len(official_accepted) + 1

    if out.exists():
        shutil.rmtree(out)
    by_id = load_candidate_map(candidate_json)
    used = used_candidate_ids(official)
    rejected = json.loads((official / "rejected.json").read_text(encoding="utf-8"))
    replay_rows = [
        row
        for row in rejected
        if row.get("reason") in REASONS and str(row.get("candidate_id")) not in used
    ]
    if len(replay_rows) < target:
        raise SystemExit(f"not enough quota replay rows: {len(replay_rows)} < {target}")

    sys.argv = [
        "replay_g_time_wave_quota_rejects.py",
        "--equation",
        "wave",
        "--strict-version",
        "strict_v3_diverse",
        "--candidate-json",
        str(candidate_json),
        "--data-root",
        str(out),
        "--prefix",
        "WSTRICTV3DGT",
        "--candidate-count",
        str(len(replay_rows)),
        "--target-count",
        str(target),
        "--start-index",
        str(start_index),
        "--seed",
        str(cli.seed),
        "--f-scale-schedule",
        "1,2,4,8,16",
        "--boundary-g-mode",
        "time_fourier",
        "--preprocess",
        "--diversity-quota-multiplier",
        "100",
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
    selected_vectors = [
        gb.forcing_shape_vector(str(row["original_f_expr"]), xs)
        for row in official_accepted
        if row.get("original_f_expr")
    ]
    accepted: list[dict[str, Any]] = []
    rejected_out: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []

    for source in replay_rows:
        if len(accepted) >= target:
            break
        idx = start_index + len(accepted)
        cand_raw = by_id[str(source["candidate_id"])]
        candidate = gb.StrictCandidate(
            candidate_id=str(cand_raw["id"]),
            family=str(cand_raw["family"]),
            original_f_expr=str(source["original_f_expr"]),
            metadata=dict(cand_raw),
        )
        vector = gb.forcing_shape_vector(candidate.original_f_expr, xs)
        max_shape_similarity = (
            max(abs(float(np.dot(vector, prior))) for prior in selected_vectors)
            if selected_vectors
            else 0.0
        )
        if max_shape_similarity >= float(args.shape_similarity_threshold):
            rejected_out.append(
                {
                    "name": source.get("name"),
                    "candidate_id": candidate.candidate_id,
                    "accepted": False,
                    "reason": "replay_shape_similarity_too_high",
                    "source_reason": source.get("reason"),
                    "max_shape_similarity": max_shape_similarity,
                    "shape_similarity_threshold": float(args.shape_similarity_threshold),
                }
            )
            print(
                f"[replay-skip] candidate={candidate.candidate_id} "
                f"reason=replay_shape_similarity_too_high max_sim={max_shape_similarity:.6f}"
            )
            continue
        name = gb.semantic_case_name(args.prefix, candidate, idx, enabled=True)
        case = gb.RuntimeCase(
            name=name,
            candidate=candidate,
            attempt_seed=int(source["attempt_seed"]),
            g=float(source["g"]),
            ic_seed=int(source["ic_seed"]),
            ic_amp=float(source["ic_amp"]),
            ic_modes=int(source["ic_modes"]),
        )
        boundary_g_spec = gb.make_boundary_g_spec(case, args)
        accepted_attempt, attempts, solution = gb.attempt_case(
            equation="wave",
            case=case,
            xs=xs,
            scales=[float(source["f_scale"])],
            policy=policy,
            args=args,
        )
        base = {
            "name": name,
            "equation_kind": "wave",
            "strict_version": args.strict_version,
            "strict_gate_policy": policy.to_dict(),
            "candidate_id": candidate.candidate_id,
            "candidate_family": candidate.family,
            "original_f_expr": candidate.original_f_expr,
            "attempt_seed": case.attempt_seed,
            "ic_seed": case.ic_seed,
            "ic_amp": case.ic_amp,
            "ic_modes": case.ic_modes,
            "g": case.g,
            "boundary_g_mode": boundary_g_spec.mode,
            "boundary_g": gb.boundary_g_spec_to_dict(boundary_g_spec),
            "attempted_scales": attempts,
            "replay_source_reason": source.get("reason"),
            "replay_source_name": source.get("name"),
        }
        if accepted_attempt is None or solution is None:
            reason = attempts[-1].get("reason", "rejected") if attempts else "rejected"
            rejected_out.append({**base, "accepted": False, "reason": reason})
            print(f"[replay-reject] {name} candidate={candidate.candidate_id} reason={reason}")
            continue

        diversity_info = dict(source.get("diversity") or {})
        diversity_info.update(
            {
                "quota_relaxed_replay": True,
                "source_reject_reason": source.get("reason"),
                "source_name": source.get("name"),
                "replay_max_shape_similarity": max_shape_similarity,
            }
        )
        trace = solution
        n_id = int(round(args.t_id_end / args.snapshot_dt)) + 1
        gb.write_meta(
            out / "json" / f"{name}.json",
            equation="wave",
            case=case,
            args=args,
            policy=policy,
            accepted_attempt=accepted_attempt,
            diversity_info=diversity_info,
            boundary_g_spec=boundary_g_spec,
            idx=idx,
        )
        gb.write_grid_csv(out / "2D" / f"{name}.csv", trace.ts[:n_id], trace.xs, trace.U[:n_id])
        gb.write_grid_csv(out / "2D" / f"{name}_ood.csv", trace.ts, trace.xs, trace.U)
        accepted_f_values = gb.scale_forcing_values(
            gb.restricted_eval_forcing(candidate.original_f_expr, trace.xs),
            float(accepted_attempt["f_scale"]),
        )
        gb.write_solver_trace_sr(
            data_root=out,
            problem=name,
            trace=trace,
            args=args,
            f_values=accepted_f_values,
            n_id=n_id,
            g=case.g,
            boundary_g_spec=boundary_g_spec,
        )
        metrics = accepted_attempt["effect_metrics"]
        diag = accepted_attempt["numerical_diagnostics"]
        record = {
            **base,
            "accepted": True,
            "reason": "accepted",
            "f_scale": accepted_attempt["f_scale"],
            "scaled_f_expr": accepted_attempt["scaled_f_expr"],
            **metrics,
            **diag,
            "diversity": gb.json_safe(diversity_info),
        }
        accepted.append(record)
        manifest.append(record)
        selected_vectors.append(vector)
        print(
            f"[replay-accept] {name} candidate={candidate.candidate_id} "
            f"source={source.get('reason')} effect_id={metrics['effect_rel_id']:.3f} "
            f"effect_ood={metrics['effect_rel_ood']:.3f} late_ood={metrics['effect_rel_late_ood']:.3f} "
            f"f_u_corr={diag['f_u_max_abs_corr']:.3f}"
        )

    if len(accepted) < target:
        raise SystemExit(f"replay underfilled: {len(accepted)} < {target}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "accepted.json").write_text(
        json.dumps(gb.json_safe(accepted), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (out / "rejected.json").write_text(
        json.dumps(gb.json_safe(rejected_out), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    gb.write_manifest_csv(out / "manifest.csv", manifest)
    gb.write_splits_csv(out / "splits.csv", accepted)
    summary = gb.build_summary(
        args=args,
        candidate_json=candidate_json,
        candidate_metadata={"supplement_replay": True, "source": str(official / "rejected.json")},
        policy=policy,
        accepted=accepted,
        rejected=rejected_out,
        diversity_state=None,
    )
    summary["replay_note"] = (
        "Runtime seed/IC/Robin g(t)/f_scale preserved from quota-rejected strict run; "
        "f=0 effect, numerical, PDE recovery, boundary, and f-u gates re-evaluated."
    )
    (out / "summary.json").write_text(
        json.dumps(gb.json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[done] replay accepted={len(accepted)} root={out}")


if __name__ == "__main__":
    main()
