# strict_v3_diverse 3000-template benchmark experiment

## Purpose

Create a new versioned strict-v3 diverse benchmark without touching strict-v2, using 3000 unique symbolic skeleton templates and retaining one numeric realization per skeleton. The official corpus is:

- `heat`: 300 accepted cases
- `wave`: 300 accepted cases
- heat/wave survivor candidate IDs are disjoint: 600 unique skeleton survivors total

All accepted cases compare the forced solution against the identical `f(x)=0` counterfactual. The effect gates were not weakened:

- `effect_rel_id >= 0.30`
- `effect_rel_ood >= 0.30`
- `effect_rel_late_ood >= 0.25`

## Generated candidate pool

- Candidate file: `data/benchmarks/strict_v3_diverse_300x2/f_candidates.json`
- Skeleton templates: 3000
- Unique skeleton signatures: 3000
- Missing skeleton signatures: 0
- Families: boundary layer, chirp phase, Fourier combo, Gaussian mixture, localized wave packet, multiscale hybrid, nested trig modulation, polynomial, product polynomial/Fourier, rational, smooth-step, sqrt-boundary mix.

## Official corpus locations

The generated data directory is ignored by git and can be regenerated from the commands below.

- Heat: `data/benchmarks/strict_v3_diverse_300x2/heat`
- Wave: `data/benchmarks/strict_v3_diverse_300x2/wave`
- Candidate pool after excluding heat survivors for wave: `data/benchmarks/strict_v3_diverse_300x2/f_candidates_wave_disjoint_after_heat.json`

## Report reading order

- `001_heat_recovery_audit/001_HEAT_RECOVERY_AUDIT.md`: heat `f` recoverability audit.
- `002_heat_symbol_structure_diagnostic/002_HEAT_SYMBOL_STRUCTURE_DIAGNOSTIC.md`: heat symbol/structure diagnostic.
- `003_heat_symbol_parameter_match/003_HEAT_SYMBOL_PARAMETER_MATCH.md`: heat symbol/parameter diagnostic.
- `004_heat_counterfactual_visual_compare/004_HEAT_COUNTERFACTUAL_VISUAL_COMPARE.md`: heat `f(x)` vs `f=0` counterfactual visual report.
- `005_heat_f_recovery_nmse_le_1e-6_visuals/005_HEAT_F_RECOVERY_NMSE_LE_1E-6_VISUALS.md`: heat low-NMSE `f` recovery visual report.
- `006_heat_llm_top_effect_50/top10_50iter_key_env/006_HEAT_LLM_TOP_EFFECT_50_SYMBOLIC_RESULT.md`: actual key-backed LLM 50-evolution symbolic/parameter result for the top-10 strongest heat counterfactual cases.
- `007_heat_llm_single_case_log_deep_dive/007_HEAT_LLM_SINGLE_CASE_LOG_DEEP_DIVE_HSTRICTV3D_GSTEPSMIX_0071.md`: one-case 50-log summary for feedback validity, MSE/NMSE behavior, and formula-match failure causes.
- `007_heat_llm_single_case_log_deep_dive/007_HEAT_LLM_SINGLE_CASE_50_ITERATION_DETAILS_HSTRICTV3D_GSTEPSMIX_0071.md`: all 50 LLM attempts expanded with per-iteration feedback, raw valid/evaluated count, validation errors, every candidate formula, candidate MSE, and direct f-vs-true NMSE/corr.
- `008_prompt_redesign_smoke/observable_feedback_dry_run/prompt_loop_smoke/HSTRICTV3D_GSTEPSMIX_0071_prompt_loop_smoke.json`: deterministic prompt-loop smoke for the no-leak observable-data-conditioned hypothesis feedback redesign.
- `008_prompt_redesign_smoke/live_llm_one_case/iterative_sr/summary.json`: key-backed one-case LLM smoke showing valid sampler JSON/candidates, parsed hypothesis feedback, and next-prompt guidance insertion.

## Acceptance summary

| Equation | Accepted | JSON files | 2D CSV files | SR dirs | Min effect ID | Min effect OOD | Min late OOD | Underfilled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| heat | 300 | 300 | 600 | 300 | 0.3005 | 0.3274 | 0.2890 | false |
| wave | 300 | 300 | 600 | 300 | 0.3001 | 0.3265 | 0.2759 | false |

Additional checks:

- Heat accepted candidate IDs unique: yes
- Wave accepted candidate IDs unique: yes
- Heat/wave candidate overlap: 0
- Shape-similarity gate for final wave: max 0.9838 < threshold 0.985

## Wave under-fill and repair note

The first disjoint wave run reached 267/300 with strict effect/numeric/shape gates. Rejection counts included many `weak_effect_id` and `solution_too_large`, plus quota saturation. To preserve the f-vs-zero effect requirement and the shape-similarity gate, the final 33 wave cases were replayed from candidates that had already passed effect/numeric/shape gates but were rejected only by quota caps.

This means:

- Effect gates were not weakened.
- Numeric stability/recovery gates were not weakened.
- Shape-similarity gate was not weakened.
- Only quota cap strictness was relaxed for the 33-case wave supplement.

Supplement script: `experiments/03_strict_v3_diverse_3000_template_benchmark/replay_wave_quota_rejects.py`

Merge script: `experiments/03_strict_v3_diverse_3000_template_benchmark/merge_wave_quota_supplement.py`

## Reproduction commands

Run from repository root. Expected final outputs are 300 heat cases, 300 wave cases, 3000 unique source skeletons, and zero heat/wave survivor overlap.

```bash
# 1) Generate the 3000-template strict_v3 source candidate cache.
uv run --with numpy python gen_data/generate_strict_v3_diverse_candidates.py \
  --count 3000 \
  --seed 20260609 \
  --prefix STRICTV3D_SKEL \
  --resamples-per-skeleton 8 \
  --json-out data/benchmarks/strict_v3_diverse_300x2/f_candidates.json \
  --csv-out data/benchmarks/strict_v3_diverse_300x2/f_candidates.csv

# 2) Generate official heat from the full 3000-template cache.
uv run --with numpy python gen_data/generate_strict_benchmarks.py \
  --equation heat \
  --strict-version strict_v3_diverse \
  --candidate-json data/benchmarks/strict_v3_diverse_300x2/f_candidates.json \
  --data-root data/benchmarks/strict_v3_diverse_300x2/heat \
  --candidate-count 3000 \
  --target-count 300 \
  --seed 20260609 \
  --f-scale-schedule 1,2,4,8,16 \
  --preprocess \
  --diversity-quota-multiplier 2.5

# 3) Exclude heat survivors so wave uses disjoint symbolic skeletons.
uv run python experiments/03_strict_v3_diverse_3000_template_benchmark/make_wave_disjoint_candidates.py \
  --source data/benchmarks/strict_v3_diverse_300x2/f_candidates.json \
  --exclude-summary data/benchmarks/strict_v3_diverse_300x2/heat/summary.json \
  --out data/benchmarks/strict_v3_diverse_300x2/f_candidates_wave_disjoint_after_heat.json

# 4) Run the primary disjoint wave pass.
# This is explicitly allowed to under-fill so the strict rejects can be audited
# before the quota-only repair pass.
uv run --with numpy python gen_data/generate_strict_benchmarks.py \
  --equation wave \
  --strict-version strict_v3_diverse \
  --candidate-json data/benchmarks/strict_v3_diverse_300x2/f_candidates_wave_disjoint_after_heat.json \
  --data-root data/benchmarks/strict_v3_diverse_300x2/wave \
  --candidate-count 2700 \
  --target-count 300 \
  --seed 20260609 \
  --f-scale-schedule 1,2,4,8,16 \
  --preprocess \
  --diversity-quota-multiplier 2.5 \
  --allow-underfill

# 5) Replay quota-only rejects into a separate supplement root.
uv run --with numpy python experiments/03_strict_v3_diverse_3000_template_benchmark/replay_wave_quota_rejects.py

# 6) Merge the supplement into the final wave root.
# The merge script recomputes final pairwise shape similarity from original_f_expr
# and fails if the final 300-case shape gate does not pass.
uv run --with numpy python experiments/03_strict_v3_diverse_3000_template_benchmark/merge_wave_quota_supplement.py

# 7) Heat recovery diagnostic.
uv run --with numpy --with pandas python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_recovery_audit.py \
  --sample-count 300 --top-k 12
```

## Heat recovery audit

Audit script: `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_recovery_audit.py`

This is not an LLM symbolic-formula benchmark. It checks whether generated heat data exposes the true forcing signal strongly enough to recover.

Results over all 300 heat cases:

- SR target vs true scaled `f`: 300/300 near-exact
- SR-target NMSE median: `1.12e-20`
- SR-target NMSE max: `5.64e-20`
- SR-target correlation median: `1.0`
- Blind dictionary baseline, top-k 12:
  - corr >= 0.85: 294/300
  - corr >= 0.70: 300/300
  - NMSE median: `0.0026`
  - NMSE p90: `0.0928`

Detailed audit: `experiments/03_strict_v3_diverse_3000_template_benchmark/001_heat_recovery_audit/001_HEAT_RECOVERY_AUDIT.md`

Low-NMSE visual report: `experiments/03_strict_v3_diverse_3000_template_benchmark/005_heat_f_recovery_nmse_le_1e-6_visuals/005_HEAT_F_RECOVERY_NMSE_LE_1E-6_VISUALS.md`

Low-NMSE visual PDF: `experiments/03_strict_v3_diverse_3000_template_benchmark/005_heat_f_recovery_nmse_le_1e-6_visuals/005_HEAT_F_RECOVERY_NMSE_LE_1E-6_VISUALS.pdf`

This plots all 30/300 rows with dictionary `NMSE <= 1e-6` as true `f(x)` vs dictionary proposal `f(x)`, with residual plots. The source structure diagnostic stores `proposal_expr` without the least-squares intercept, so this visual report replays the dictionary fit and includes the intercept before plotting.

## LLM prompt redesign smoke

Prompt-loop smoke artifact:
`experiments/03_strict_v3_diverse_3000_template_benchmark/008_prompt_redesign_smoke/observable_feedback_dry_run/prompt_loop_smoke/HSTRICTV3D_GSTEPSMIX_0071_prompt_loop_smoke.json`

Live one-case LLM smoke summary:
`experiments/03_strict_v3_diverse_3000_template_benchmark/008_prompt_redesign_smoke/live_llm_one_case/iterative_sr/summary.json`

Purpose:

- Replace the previous leaky/over-broad strict-v3 sampler prompt with an observable-data-conditioned prompt in the style of the user-provided ODE prompt.
- Add a separate post-evaluation hypothesis generator whose concise guidance is injected through an explicit post-`select_best` hook and then pasted into the next sampler prompt.
- Verify switchable evidence modes without changing optimizer, scoring, corpus generation, or running the full 300-case benchmark.

Dry-run result on the previously inspected single case:

- LLM-visible prompt leakage markers: 0
- Hidden problem id in LLM-visible prompt: no
- True forcing expression in LLM-visible prompt: no
- Hidden generator metadata markers (`candidate_family`, grammar/shape bucket fields): no
- Over-specific old prompt words (`Gaussian`, `rational bump`, `Fourier`): no
- Hypothesis guidance inserted into next sampler prompt: yes

Live key-backed one-case result on the same case:

- Status: `llm_success`
- Sampler raw responses parsed: yes
- Valid sampler candidates: yes
- Hypothesis feedback records: 2
- Hypothesis feedback parse errors: 0
- Hypothesis guidance inserted into the next sampler prompt: yes
- Sampler success, hypothesis success, and combined success are separated in `rows.json` and aggregated in `summary.json`.
- Hypothesis status is surfaced in `rows.json` and aggregated in `summary.json` as `hypothesis_feedback_summary`.
- LLM-visible sampler/hypothesis prompts passed persisted parse/no-leak/no-pollution checks in `prompt_leakage_summary` (`parse_error_count`, `leakage_marker_count`, and `pollution_marker_count` are all 0).

Prompt variant note:

- `observable_v1`: current no-leak observable-data-conditioned prompt.
- `base`: same required-condition prompt without the extra observable search guidance.
- `shape_v2`: deprecated compatibility alias for `observable_v1`; the old shape-diverse wording is intentionally retired because it pushed over-specific unsupported families into the sampler.

Reproduction command:

```bash
uv run --with numpy --with pandas python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py \
  --root data/benchmarks/strict_v3_diverse_300x2 \
  --problems HSTRICTV3D_GSTEPSMIX_0071 \
  --output-dir experiments/03_strict_v3_diverse_3000_template_benchmark/008_prompt_redesign_smoke \
  --run-id observable_feedback_dry_run \
  --prompt-variant observable_v1 \
  --hypothesis-feedback three_way_plus_residual \
  --dry-run-prompt-loop \
  --dry-run-hypothesis \
  --evolution-num 2 \
  --max-retries 0
```

Live smoke command:

```bash
uv run --with numpy --with pandas --with scipy \
  --with langchain-openai --with langchain-core --with langgraph \
  --with python-dotenv --with pydantic --with tqdm python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py \
  --root data/benchmarks/strict_v3_diverse_300x2 \
  --problems HSTRICTV3D_GSTEPSMIX_0071 \
  --output-dir experiments/03_strict_v3_diverse_3000_template_benchmark/008_prompt_redesign_smoke \
  --run-id live_llm_one_case \
  --prompt-variant observable_v1 \
  --hypothesis-feedback three_way_plus_residual \
  --evolution-num 2 \
  --max-retries 0 \
  --timeout 240
```

## Heat symbol/structure diagnostic

Diagnostic script: `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_symbol_structure_diagnostic.py`

This compares each true heat forcing formula against the blind dictionary proposal from the heat recovery audit. It is still not an LLM formula-match score; it checks primitive-symbol and broad-structure similarity row by row.

Results over all 300 heat cases:

- Strong symbolic/structural match: 192/300
- Structure OK with partial symbols: 7/300
- Partial structure: 72/300
- Numeric shape OK but structure missed: 29/300
- Full required-structure recall: 203/300
- Required-structure recall >= 0.5: 271/300
- Full symbol recall: 194/300
- Symbol recall >= 0.8: 250/300
- Symbol recall >= 0.5: 296/300

Main misses are expected blind-dictionary gaps rather than PDE data invisibility: `sqrt`, nested/multiscale composition labels, and some rational/boundary cases are numerically approximated well but not symbolically recovered.

Detailed diagnostic: `experiments/03_strict_v3_diverse_3000_template_benchmark/002_heat_symbol_structure_diagnostic/002_HEAT_SYMBOL_STRUCTURE_DIAGNOSTIC.md`

Row-level files:

- `experiments/03_strict_v3_diverse_3000_template_benchmark/002_heat_symbol_structure_diagnostic/heat_symbol_structure_rows.csv`
- `experiments/03_strict_v3_diverse_3000_template_benchmark/002_heat_symbol_structure_diagnostic/heat_symbol_structure_rows.json`

## Heat symbol/parameter-only diagnostic

Diagnostic script: `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_symbol_parameter_match.py`

This diagnostic does **not** score NMSE or correlation. It parses each true heat forcing formula and blind dictionary proposal into primitive symbolic atoms, then checks only whether the proposal has matching symbols and near-matching internal symbolic parameters: frequency, phase, center, sigma, rational width, step sharpness, polynomial degree, and sqrt side/kind. Linear amplitude coefficients are not scored because the blind dictionary proposal often uses extra basis atoms; direct coefficient comparison is only meaningful after the symbolic basis is aligned.

Results over all 300 heat cases:

- All true symbol classes present: 158/300
- All true symbol/parameter atoms matched: 37/300
- Clean exact-ish match with no extra proposal atoms: 0/300
- Rows with extra proposal atoms: 300/300
- Extra proposal atoms total: 3214
- Extra proposal atoms median per row: 11
- Atom parameter recall = 1.0: 37/300
- Atom parameter recall >= 0.5: 89/300

Per-atom matched/true counts:

| atom class | matched / true |
| --- | ---: |
| boundary | 13/19 |
| chirp | 0/14 |
| gaussian | 62/154 |
| nested_trig | 0/23 |
| polynomial | 3/131 |
| rational | 27/111 |
| sqrt | 0/32 |
| step | 24/107 |
| trig | 117/291 |

Conclusion: the current blind dictionary proposal can often include coarse symbol classes, but it is **not** recovering the exact formula skeleton plus parameters. The hardest misses are `sqrt`, `nested_trig`, `chirp`, polynomial structure, rational widths/centers, and step locations/sharpness.

Detailed diagnostic: `experiments/03_strict_v3_diverse_3000_template_benchmark/003_heat_symbol_parameter_match/003_HEAT_SYMBOL_PARAMETER_MATCH.md`

Row-level files:

- `experiments/03_strict_v3_diverse_3000_template_benchmark/003_heat_symbol_parameter_match/heat_symbol_parameter_rows.csv`
- `experiments/03_strict_v3_diverse_3000_template_benchmark/003_heat_symbol_parameter_match/heat_symbol_parameter_rows.json`
- `experiments/03_strict_v3_diverse_3000_template_benchmark/003_heat_symbol_parameter_match/heat_symbol_parameter_summary.json`

## Heat f-vs-zero visual spot check

Visual report: `experiments/03_strict_v3_diverse_3000_template_benchmark/004_heat_counterfactual_visual_compare/004_HEAT_COUNTERFACTUAL_VISUAL_COMPARE.md`

PDF report: `experiments/03_strict_v3_diverse_3000_template_benchmark/004_heat_counterfactual_visual_compare/004_HEAT_COUNTERFACTUAL_VISUAL_COMPARE.pdf`

This regenerates the same-IC/BC/PDE `f=0` counterfactual for the strongest heat cases and compares it against the saved `f≠0` solution over the full OOD window `t ∈ [0, 10]`. The selection ranks all 300 heat cases by `effect_ood + late_ood + final_ood`, reviews the top 50 candidates, and reports the top 10. The Markdown, plot labels, and PDF are written in Korean for first-time readers and include plain-language explanations of `U_f`, `U_0`, `f(x)`, ID/OOD windows, and each numeric metric. Formula constants are displayed to two decimal places; non-formula numeric metrics use scientific notation.

Spot-check summary:

- Reported cases: 10/300 heat cases, selected from the top-50 effect-ranked candidate pool.
- All 10 use the same initial condition for `U_f` and regenerated `U_0` (`max |U_f(0)-U_0(0)|` range `2.2204e-16` to `8.3267e-16`)
- Selection-score range: `4.1542e+00` to `4.9437e+00`
- Recomputed effect_id range: `3.0515e-01` to `5.2995e-01`
- Recomputed effect_ood range: `1.3359e+00` to `1.7003e+00`
- Recomputed late_ood range: `1.3871e+00` to `1.6787e+00`
- OOD diff RMS range: `2.7866e-02` to `1.7836e+00`
- OOD max absolute difference range: `1.1363e-01` to `5.2581e+00`

## Heat top-effect LLM 50-evolution symbolic result

Runner script: `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py`

Report script: `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_report.py`

Main report: `experiments/03_strict_v3_diverse_3000_template_benchmark/006_heat_llm_top_effect_50/top10_50iter_key_env/006_HEAT_LLM_TOP_EFFECT_50_SYMBOLIC_RESULT.md`

This is the actual OpenRouter/LLM run, not a report-only budget label. The runner maps `.env` key `KEY` to `OPENROUTER_API_KEY` before importing the existing strict-v2 iterative SR runtime. Secrets are not written to the run artifacts.

Configuration:

- Cases: strongest 10 heat rows from `004_heat_counterfactual_visual_compare/heat_counterfactual_visual_compare_rows.json`
- Model: `google/gemini-2.5-flash-lite`
- `evolution_num`: 50
- Candidate equations per iteration: 3
- Prompt variant: `shape_v2`

LLM execution status:

- Row count: 10
- LLM success: 10
- Fallback / credential blocked / parse error / validation error / runtime error rows: 0

Symbol/parameter result, scoring only true `f` vs LLM best `f` primitive symbols and internal parameters:

- Clean exact-ish symbolic+parameter matches: 0/10
- All true symbol classes present: 4/10
- All true atom parameters matched: 0/10
- Atom parameter recall = 1: 0/10
- Atom parameter recall >= `5.0000e-01`: 1/10
- Symbol-class recall = 1: 4/10
- Symbol-class recall >= `5.0000e-01`: 5/10

Interpretation: this top-effect heat subset is visibly and numerically distinguishable from `f=0`, and all 10 rows ran through the LLM loop successfully, but the current prompt/search still does **not** recover the exact forcing formula. It often lands on numerically plausible surrogate shapes; internal parameters such as Gaussian center/sigma, rational center/width, trig frequency, step location/sharpness, and polynomial powers are mostly wrong.

## Single-case LLM log deep dive

Deep-dive script: `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_single_case_log_deep_dive.py`

Main report: `experiments/03_strict_v3_diverse_3000_template_benchmark/007_heat_llm_single_case_log_deep_dive/007_HEAT_LLM_SINGLE_CASE_LOG_DEEP_DIVE_HSTRICTV3D_GSTEPSMIX_0071.md`

This analyzes exactly one case, `HSTRICTV3D_GSTEPSMIX_0071`, across all 50 local LLM iteration logs.

Key findings:

- The feedback MSE numbers were internally valid: prompt previous-MSE mismatches were 0/49 transitions.
- Global-best improvements happened only at iterations `[1, 2, 7, 20, 21, 49]`.
- The longest no-improvement window was 27 iterations, from 22 through 48.
- Final forward-solve OOD NMSE was `1.5440e-03`, but directly recomputed final `f`-vs-true NMSE was `3.7279e-02`.
- The final proposal matched one step-like atom but missed the second true step and used broad rational/trig surrogate terms.

Interpretation: the failure is not a key/API issue and not a corrupted feedback-number issue. The scalar feedback is too weak for formula identity: it gives only the previous selected MSE and formula, not residual-localization or parameter-direction information. The heat equation also smooths forcing errors, so a numerically plausible surrogate can score well in forward `u` NMSE while still failing symbolic/parameter recovery.

## Verification commands run

```bash
uv run --with numpy --with pandas python -m unittest \
  tests.test_strict_v3_diverse_generation \
  tests.test_strict_counterfactual \
  tests.test_strict_smoke_outputs

uv run --with numpy --with pandas python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_recovery_audit.py \
  --sample-count 300 --top-k 12 \
  --output-dir /tmp/pdesr_heat_recovery_audit

uv run --with numpy --with pandas python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_symbol_structure_diagnostic.py \
  --top-k 12

uv run --with numpy --with pandas --with matplotlib python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_f_recovery_low_nmse_visuals.py

uv run --with reportlab --with pillow python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_f_recovery_low_nmse_visuals_pdf.py

uv run python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_symbol_parameter_match.py

uv run --with numpy --with matplotlib python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_counterfactual_visual_compare.py \
  --evolution-num 50

uv run --with reportlab --with pillow python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_counterfactual_visual_compare_pdf.py

/home/sum/miniconda3/bin/conda run -n pdesr python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py \
  --top-count 1 \
  --evolution-num 1 \
  --run-id smoke_1iter_keycheck \
  --timeout 180 \
  --max-retries 1

/home/sum/miniconda3/bin/conda run -n pdesr python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py \
  --top-count 10 \
  --evolution-num 50 \
  --run-id top10_50iter_key_env \
  --timeout 180 \
  --max-retries 1 \
  --prompt-variant shape_v2

/home/sum/miniconda3/bin/conda run -n pdesr python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_report.py \
  --run-dir experiments/03_strict_v3_diverse_3000_template_benchmark/006_heat_llm_top_effect_50/top10_50iter_key_env

/home/sum/miniconda3/bin/conda run -n pdesr python \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_single_case_log_deep_dive.py

uv run python -m py_compile \
  gen_data/generate_strict_v3_diverse_candidates.py \
  gen_data/generate_strict_benchmarks.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_recovery_audit.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_symbol_structure_diagnostic.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_f_recovery_low_nmse_visuals.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_f_recovery_low_nmse_visuals_pdf.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_symbol_parameter_match.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_counterfactual_visual_compare.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_counterfactual_visual_compare_pdf.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_report.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_single_case_log_deep_dive.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/make_wave_disjoint_candidates.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/replay_wave_quota_rejects.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/merge_wave_quota_supplement.py \
  tests/test_strict_v3_diverse_generation.py
```

All completed successfully. Unit tests: 21 passed.
