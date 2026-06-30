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

## Run tests

```bash
uv run --with-requirements requirements.txt --with pytest python -m pytest -q
```
# PDE_SR
