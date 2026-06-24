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

## Run tests

```bash
uv run --with-requirements requirements.txt --with pytest python -m pytest -q
```
# PDE_SR
