# PDESR

PDE symbolic-regression experiments and benchmark tooling.

## Quick layout

- `src/pdesr/` — reusable/core Python implementation.
- `main.py` and root `*.py` wrappers — temporary compatibility shims for old commands/imports.
- `gen_data/` — benchmark and dataset generation scripts.
- `experiments/` — self-contained experiment packages for new work, plus legacy
  colocated artifacts.
  - `experiments/09_strict_fxt_heat_benchmark/` — corrected strict
    `f(t,x)` heat suite evidence root for G001; verify with
    `scripts/verify_fxt_heat_suite.py` and exclude experiment-08, `ID_01`, and
    legacy `f(x)` evidence.
  - `experiments/10_strict_fxt_heat_wave_100_benchmark/` — strict
    100-case heat+wave `f(t,x)` benchmark; verify with
    `scripts/verify_strict_fxt_heat_wave_suite.py`.
  - `experiments/11_fxt_heat_wave_100_experiments/` — local non-oracle
    baselines, oracle/diagnostic upper bounds, leakage audit, and aggregate report
    for the 100-case benchmark.
- `data/` — canonical input datasets and benchmark corpora.
- `docs/` — stable research docs, public plans, experiment reports, curated assets, and LaTeX sources.
- `results/` — shared or cross-experiment generated outputs when they should not live under one experiment package.
- `scripts/` — small repository utility commands.
- `tests/` — regression tests and verification helpers.

See [`docs/repository_layout.md`](docs/repository_layout.md) for placement rules and migration notes.

## New experiment folders

New experiments should start as self-contained packages under numbered folders like `experiments/07_<experiment_slug>/`. The experiment folder is the home for experiment-specific code, configuration, planning notes, dataset references, run commands, raw-output location, and final report.

Self-contained does **not** mean copying large, canonical, or shared datasets into the experiment folder. Put those references in a dataset manifest and keep the actual data in `data/` or an external location. Use `experiments/01_template/` as the starting scaffold, then rename the copy to the next `NN_<experiment_slug>` slot.

## Strict f(t,x) heat benchmark suite

The corrected G001 benchmark root is
[`experiments/09_strict_fxt_heat_benchmark/`](experiments/09_strict_fxt_heat_benchmark/).
It is the repository-local evidence surface for the strict time-dependent heat
forcing task:

- benchmark target: heat PDE suites with `q(t,x)=gamma*f(t,x)` as the primary
  identifiable source;
- verifier: `scripts/verify_fxt_heat_suite.py` against
  `experiments/09_strict_fxt_heat_benchmark/suite_v1`;
- summary artifact:
  [`experiments/09_strict_fxt_heat_benchmark/suite_v1/summary.json`](experiments/09_strict_fxt_heat_benchmark/suite_v1/summary.json);
- derivative/baseline arm report:
  [`experiments/09_strict_fxt_heat_benchmark/suite_v1/derivative_arms/summary.json`](experiments/09_strict_fxt_heat_benchmark/suite_v1/derivative_arms/summary.json);
- two-image sampler feedback manifest:
  [`experiments/09_strict_fxt_heat_benchmark/suite_v1/multimodal_feedback/manifest.json`](experiments/09_strict_fxt_heat_benchmark/suite_v1/multimodal_feedback/manifest.json);
- formula-match-first smoke report:
  [`experiments/09_strict_fxt_heat_benchmark/suite_v1/formula_match_experiment/REPORT.md`](experiments/09_strict_fxt_heat_benchmark/suite_v1/formula_match_experiment/REPORT.md);
- exclusion rule: experiment-08 smoke outputs, historical `f(x)` assets such as
  `ID_01`, and `experiments/06_large_pde` are not benchmark evidence for G001.


## Strict f(t,x) heat+wave 100-case benchmark and experiments

The latest completed benchmark/evaluation pass is the strict heat+wave 100-case
suite:

- benchmark root:
  [`experiments/10_strict_fxt_heat_wave_100_benchmark/`](experiments/10_strict_fxt_heat_wave_100_benchmark/)
- verifier:
  `scripts/verify_strict_fxt_heat_wave_suite.py`
- local experiment root:
  [`experiments/11_fxt_heat_wave_100_experiments/`](experiments/11_fxt_heat_wave_100_experiments/)
- aggregate report:
  [`experiments/11_fxt_heat_wave_100_experiments/results_v1/REPORT.md`](experiments/11_fxt_heat_wave_100_experiments/results_v1/REPORT.md)

Current result status:

- 100 accepted cases: 50 heat and 50 wave.
- Families: polynomial 26, Fourier 26, localized 24, mixed 24.
- Non-oracle arms are leakage-bounded to observed `u_forced`, `t`, `x`, split
  masks, and declared PDE/run parameters before prediction freeze.
- External LLM/SR/API calls were not executed in this pass; they are recorded as
  dry-run/credential-gated candidates.

Companion research notes:

- [`docs/latest_experiment_results_summary.md`](docs/latest_experiment_results_summary.md)
- [`docs/related_work_citations.md`](docs/related_work_citations.md)
- [`docs/llm_symbolic_formula_search_plan.md`](docs/llm_symbolic_formula_search_plan.md)

## Run tests

```bash
uv run --with-requirements requirements.txt --with pytest python -m pytest -q
```
