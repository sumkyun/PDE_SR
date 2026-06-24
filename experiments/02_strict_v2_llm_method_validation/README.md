# strict_v2 LLM method-validation

This experiment package evaluates forcing-shape recovery on the versioned
`data/benchmarks/strict_v2/{heat,wave}` corpus only.

## Current answer

The benchmark corpus contains 200 accepted problems: 100 heat and 100 wave.
Only the clean/non-leaky Gemini LLM evaluation is limited so far: it was an
8-problem pilot subset sampled from that 200-problem corpus. On that pilot,
iterative SR recovered the forcing shape reasonably on 6/8 problems but failed
on two localized wave forcings. The all-200 `shape_v2` LLM run exists, but it is
a generator-prior/oracle-guided ablation; do **not** cite it as clean blind
benchmark performance.

Primary documents:

- `RESULT_REPORT.md` — clean-first experiment summary and run registry
- `ALL_200_RESULTS.md` — heat 100 + wave 100 전체 run의 f NMSE와 수식 심볼 일치 결과
- `SYMBOLIC_RECOVERY_HYPOTHESIS_RESULTS.md` — 심볼 복원 가설 sweep 결과와 다음 실험 우선순위
- `SYMBOLIC_RECOVERY_MATCHED_44_SIMPLIFIED.md` — coarse symbol-set match 44개의 계산된 계수 형태와 benchmark 단순성 진단
- `FORCING_FAILURE_CHARACTERISTICS.md` — characteristics of forcing terms that
  the clean run failed to recover
- top-level symlink: `../strict_v2_llm_method_validation_report.md`

## Constraints encoded in the runners

- model must be exactly `google/gemini-2.5-flash-lite`
- data root must be `data/benchmarks/strict_v2`
- no legacy `data/json`, `data/2D`, or `data/sr` reads are used by the adapter
- outputs go under fresh no-overwrite run dirs in `outputs/`
- fallback/parse/credential/validation failures are not counted as LLM success
- comparison metrics evaluate recovered `f_hat(x)` against true `f(x)` on a dense grid

## Run registry

| class | run | clean? | purpose |
|---|---|---:|---|
| clean pilot | `outputs/pilot_strict_v2_llm_eight_20260608T055558Z/` | yes | 8-problem Gemini weak-form + iterative SR pilot |
| clean comparison | `outputs/strict_v2_compare_eight_shape_v2_20260608T064234Z/comparison/` | partially | compare clean `base_iter8` with weak/zero baselines; also contains leaky `shape_v2_eight` row |
| leaky ablation | `outputs/strict_v2_shape_v2_eight_20260608T063824Z/` | no | 8-problem high-budget generator-prior prompt ablation |
| leaky ablation | `outputs/strict_v2_shape_v2_hard_20260608T063448Z/` | no | re-run two hard wave failures with generator-prior prompt |
| leaky ablation | `outputs/strict_v2_shape_v2_all_screen3_20260608T064356Z/` | no | all-200 low-budget generator-prior screening |
| leaky comparison | `outputs/strict_v2_compare_all_shape_v2_screen3_fixed_20260608T073835Z/comparison/` | no | all-200 comparison of leaky `shape_v2` against zero/weak baselines |
| clean symbolic sweep | `outputs/strict_v2_symbolic_hypothesis_sweep_20260609/symbolic_hypothesis_sweep/` | yes | all-200 sparse/MDL/pruning hypotheses for symbol recovery; hidden formulas used only for evaluation |

## Repro commands

Clean 8-problem pilot summary already exists under the output directory above.
To run a future clean all-200 experiment, keep the prompt generic: do not include
benchmark generator family names, center lists, or other strict_v2 priors.

```bash
/home/sum/miniconda3/bin/conda run -n pdesr python experiments/02_strict_v2_llm_method_validation/iterative_sr_pilot.py \
  --run-id strict_v2_clean_all_YYYYMMDDTHHMMSSZ \
  --root data/benchmarks/strict_v2 \
  --model google/gemini-2.5-flash-lite \
  --phase all \
  --prompt-variant base \
  --evolution-num 3 \
  --num-equations 3 \
  --max-params 12
```


Symbolic-recovery hypothesis sweep:

```bash
/home/sum/miniconda3/bin/conda run -n pdesr env PYTHONPATH=. python experiments/02_strict_v2_llm_method_validation/symbolic_recovery_hypothesis_sweep.py \
  --run-id strict_v2_symbolic_hypothesis_sweep_YYYYMMDD \
  --problem-scope all \
  --expanded-max-terms 8 \
  --legacy-max-terms 5 \
  --prune-thresholds 0.2 \
  --mdl-lambdas 0.35 0.75
```

To reproduce the existing leaky all-200 ablation, use the command recorded in
`RESULT_REPORT.md`, but label it as leaky/oracle-guided.
