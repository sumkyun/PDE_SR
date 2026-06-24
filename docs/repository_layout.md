# Repository layout

This project keeps reusable code and canonical data in stable shared locations while making new experiments self-contained under numbered `experiments/NN_<experiment>/` folders.

```text
.
├── src/pdesr/       # importable core library and CLI implementation
├── main.py          # legacy CLI wrapper for `python main.py`
├── *.py             # legacy import wrappers for old `import evolution` style code
├── gen_data/        # benchmark/data generation scripts
├── experiments/     # numbered experiment-package folders only
├── data/            # input datasets and benchmark corpora
├── docs/            # stable docs, public plans, reports, assets, and LaTeX sources
├── results/         # shared/cross-experiment generated outputs and reports
├── scripts/         # small repo utility commands
└── tests/           # regression tests and verification helpers
```

## Placement rules

- **Core implementation**: put reusable Python code in `src/pdesr/`.
- **Compatibility entry points**: keep root wrappers small; they exist only to avoid breaking existing scripts that import root modules.
- **Experiment packages**: start new experiments in numbered folders like `experiments/07_<experiment>/` as self-contained packages. Keep experiment-specific code, config, planning notes, dataset manifest, run entrypoint, raw-output target, and result report discoverable from that folder.
- **Experiment-local code**: code that is specific to one experiment may live in that experiment package for reproducibility, even if it duplicates another experiment. Promote only stable reusable code to `src/pdesr/` in a separate refactor.

- **Experiments root hygiene**: keep `experiments/` itself folder-only. Do not put README files, report symlinks, loose scripts, loose configs, or loose outputs directly under `experiments/`; each item belongs inside a numbered experiment folder or under `docs/`/`results/` as appropriate.
- **Experiment data references**: do not copy large, canonical, or shared datasets into experiment folders. Record them in a dataset manifest with paths, generation commands, versions, and checksums.
- **New generated outputs**: write raw experiment outputs under the experiment package's ignored `outputs/` directory, or under `results/<experiment-or-date>/` when a run intentionally needs a shared generated-output location. Track only durable summaries/reports by default.
- **Stable docs/plans/reports**: put explanations, methodology, handoffs, public plans, experiment reports, and LaTeX sources under `docs/`.
- **Curated assets**: promote only final figures/diagrams/PDFs to `docs/assets/`.
- **Datasets**: keep canonical input data under `data/`; do not mix run outputs into `data/` unless they are generated benchmark corpora intentionally consumed by tests/scripts.

## Current compatibility note

Historical artifacts are grouped under numbered legacy folders in `experiments/` and logs remain under `logs/` because many reports and scripts reference those paths directly. New experiments should start from `experiments/01_template/`; migrate old artifacts only when the corresponding references are updated in the same change.

## New experiment template

Use `experiments/01_template/` when starting a new experiment. Copy it to the next numbered folder, for example `experiments/07_<experiment_slug>/`, fill the experiment card, plan, config, dataset manifest, run entrypoint, and result report, and keep raw generated runs under ignored `outputs/`.

## Top-level cleanup note

Top-level `docs/assets/`, `docs/planning/`, `docs/latex/`, and `docs/experiments/reports/` hold documentation-adjacent material so the repository root stays focused on code, data, experiments, generated results, and tests. Keep `results/` top-level because scripts and tests use it as a generated-output root.
