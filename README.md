# PDESR

PDE symbolic-regression experiments and benchmark tooling.

## Quick layout

- `src/pdesr/` — reusable/core Python implementation.
- `main.py` and root `*.py` wrappers — temporary compatibility shims for old commands/imports.
- `gen_data/` — benchmark and dataset generation scripts.
- `experiments/` — self-contained experiment packages for new work, plus legacy colocated artifacts.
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

The corrected benchmark for the current f(t,x)-only experiment is
[`experiments/09_strict_fxt_heat_benchmark/`](experiments/09_strict_fxt_heat_benchmark/).
It generates new heat-equation data with explicit time-space sources only:
`u_t = alpha*u_xx + beta*u + gamma*f(t,x)`.

Use this root for G001+ experiments; do **not** use `ID_01`,
`experiments/06_large_pde`, experiment-08 smoke artifacts, or any f(x)-only
benchmark evidence.

```bash
python experiments/09_strict_fxt_heat_benchmark/generate_strict_fxt_heat.py \
  --output-root experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --accepted-target 4
python scripts/verify_fxt_heat_suite.py experiments/09_strict_fxt_heat_benchmark/suite_v1 --min-accepted 4
```

## Run tests

```bash
uv run --with-requirements requirements.txt --with pytest python -m pytest -q
```
# PDE_SR
