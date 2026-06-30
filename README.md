# PDESR

PDE symbolic-regression experiments and benchmark tooling.

## Quick layout

- `src/pdesr/` — reusable/core Python implementation.
- `main.py` and root `*.py` wrappers — temporary compatibility shims for old
  commands/imports.
- `gen_data/` — benchmark and dataset generation scripts.
- `experiments/` — self-contained experiment packages for new work, plus legacy
  colocated artifacts.
  - `experiments/08_fxt_gpu_benchmark/` — strict true `f(t,x)` heat smoke;
    scores `q(t,x)=gamma*f(t,x)` and explicitly excludes legacy `f(x)`
    evidence such as `ID_01`/`06_large_pde`.
- `data/` — canonical input datasets and benchmark corpora.
- `docs/` — stable research docs, public plans, experiment reports, curated
  assets, and LaTeX sources.
- `results/` — shared or cross-experiment generated outputs when they should
  not live under one experiment package.
- `scripts/` — small repository utility commands.
- `tests/` — regression tests and verification helpers.

See [`docs/repository_layout.md`](docs/repository_layout.md) for placement
rules and migration notes.

## New experiment folders

New experiments should start as self-contained packages under numbered folders
like `experiments/07_<experiment_slug>/`. The experiment folder is the home for
experiment-specific code, configuration, planning notes, dataset references, run
commands, raw-output location, and final report.

Self-contained does **not** mean copying large, canonical, or shared datasets
into the experiment folder. Put those references in a dataset manifest and keep
the actual data in `data/` or an external location. Use
`experiments/01_template/` as the starting scaffold, then rename the copy to the
next `NN_<experiment_slug>` slot.

## Strict f(t,x) heat benchmark smoke

The task-08 smoke benchmark lives in
[`experiments/08_fxt_gpu_benchmark/`](experiments/08_fxt_gpu_benchmark/). It is
the repository-local integration surface for the true time-dependent forcing
task:

- benchmark target: synthetic heat PDE with `q(t,x)=gamma*f(t,x)` as the
  primary identifiable source;
- CLI smoke: `python experiments/08_fxt_gpu_benchmark/run_smoke.py --device auto
  --output experiments/08_fxt_gpu_benchmark/reports/smoke_report.json`;
- summary artifact:
  [`experiments/08_fxt_gpu_benchmark/SMOKE_REPORT.md`](experiments/08_fxt_gpu_benchmark/SMOKE_REPORT.md);
- exclusion rule: historical `f(x)` assets such as `ID_01` and
  `experiments/06_large_pde` are not benchmark evidence for this task.

## Run tests

```bash
uv run --with-requirements requirements.txt --with pytest python -m pytest -q
```
