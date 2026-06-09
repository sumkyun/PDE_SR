#!/usr/bin/env python3
"""Replay strict wave candidates that passed effect/numeric gates but failed diversity quota.

This is an experiment repair utility: it preserves the runtime seed, IC, BC, and
accepted f_scale from a prior strict run's rejected.json, then writes a separate
supplement root. It does not weaken f=0 counterfactual effect gates.
"""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gen_data.generate_strict_benchmarks as gb

ROOT = Path("data/benchmarks/strict_v3_diverse_300x2")
OFFICIAL = ROOT / "wave"
SUPP_A = ROOT / "wave_supplement_from_diversity_rejects"
OUT = ROOT / "wave_supplement_quota_replay_runtime"
CANDIDATES = ROOT / "f_candidates_wave_disjoint_after_heat.json"
OLD_REJECTED = OFFICIAL / "rejected.json"
TARGET = 33
START_INDEX = 268
REASONS = {"quota_shape_full", "quota_effect_full"}


def load_candidate_map() -> dict[str, dict]:
    raw = json.load(CANDIDATES.open())
    return {row["id"]: row for row in raw["candidates"]}


def used_candidate_ids() -> set[str]:
    used: set[str] = set()
    for folder in [OFFICIAL / "json"]:
        if not folder.exists():
            continue
        for path in folder.glob("*.json"):
            meta = json.load(path.open())
            used.add(str(meta["generation"]["candidate_id"]))
    return used


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    by_id = load_candidate_map()
    used = used_candidate_ids()
    rejected = json.load(OLD_REJECTED.open())
    replay_rows = [
        row
        for row in rejected
        if row.get("reason") in REASONS and row.get("candidate_id") not in used
    ]
    if len(replay_rows) < TARGET:
        raise SystemExit(f"not enough replay rows: {len(replay_rows)} < {TARGET}")

    sys.argv = [
        "replay_wave_quota_rejects.py",
        "--equation",
        "wave",
        "--strict-version",
        "strict_v3_diverse",
        "--candidate-json",
        str(CANDIDATES),
        "--data-root",
        str(OUT),
        "--candidate-count",
        str(len(replay_rows)),
        "--target-count",
        str(TARGET),
        "--start-index",
        str(START_INDEX),
        "--seed",
        "20260609",
        "--f-scale-schedule",
        "1,2,4,8,16",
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
    accepted: list[dict] = []
    rejected_out: list[dict] = []
    manifest: list[dict] = []

    for source in replay_rows:
        if len(accepted) >= TARGET:
            break
        idx = START_INDEX + len(accepted)
        cand_raw = by_id[source["candidate_id"]]
        candidate = gb.StrictCandidate(
            candidate_id=str(cand_raw["id"]),
            family=str(cand_raw["family"]),
            original_f_expr=str(source["original_f_expr"]),
            metadata=dict(cand_raw),
        )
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
        # Re-solve exactly the previously accepted scale. It must still pass the
        # strict f-vs-zero effect gates; if not, this script fails loudly.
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
        diversity_info.update({
            "quota_relaxed_replay": True,
            "source_reject_reason": source.get("reason"),
            "source_name": source.get("name"),
        })
        trace = solution
        n_id = int(round(args.t_id_end / args.snapshot_dt)) + 1
        gb.write_meta(
            OUT / "json" / f"{name}.json",
            equation="wave",
            case=case,
            args=args,
            policy=policy,
            accepted_attempt=accepted_attempt,
            diversity_info=diversity_info,
            idx=idx,
        )
        gb.write_grid_csv(OUT / "2D" / f"{name}.csv", trace.ts[:n_id], trace.xs, trace.U[:n_id])
        gb.write_grid_csv(OUT / "2D" / f"{name}_ood.csv", trace.ts, trace.xs, trace.U)
        accepted_f_values = gb.scale_forcing_values(
            gb.restricted_eval_forcing(candidate.original_f_expr, trace.xs),
            float(accepted_attempt["f_scale"]),
        )
        gb.write_solver_trace_sr(
            data_root=OUT,
            problem=name,
            trace=trace,
            args=args,
            f_values=accepted_f_values,
            n_id=n_id,
            g=case.g,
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
        print(
            f"[replay-accept] {name} candidate={candidate.candidate_id} "
            f"source={source.get('reason')} effect_id={metrics['effect_rel_id']:.3f} "
            f"effect_ood={metrics['effect_rel_ood']:.3f} late_ood={metrics['effect_rel_late_ood']:.3f}"
        )

    if len(accepted) < TARGET:
        raise SystemExit(f"replay underfilled: {len(accepted)} < {TARGET}")

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(gb.json_safe(accepted), (OUT / "accepted.json").open("w"), ensure_ascii=False, indent=2, allow_nan=False)
    json.dump(gb.json_safe(rejected_out), (OUT / "rejected.json").open("w"), ensure_ascii=False, indent=2, allow_nan=False)
    gb.write_manifest_csv(OUT / "manifest.csv", manifest)
    gb.write_splits_csv(OUT / "splits.csv", accepted)
    summary = gb.build_summary(
        args=args,
        candidate_json=CANDIDATES,
        candidate_metadata={"supplement_replay": True, "source": str(OLD_REJECTED)},
        policy=policy,
        accepted=accepted,
        rejected=rejected_out,
        diversity_state=None,
    )
    summary["replay_note"] = "Runtime seed/IC/BC/f_scale preserved from prior diversity-rejected strict run; f-vs-zero gates re-evaluated."
    json.dump(gb.json_safe(summary), (OUT / "summary.json").open("w"), ensure_ascii=False, indent=2, allow_nan=False)
    print(f"[done] replay accepted={len(accepted)} root={OUT}")


if __name__ == "__main__":
    main()
