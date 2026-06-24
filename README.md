# PDESR large PDE experiment

This branch is intentionally reduced to the current experiment only.

## Kept scope

- `experiments/06_large_pde/` — experiment code, config, plan, manifest, tracked datasets, and ignored output locations.
- `tests/test_large_pde_adapter.py` — regression tests for the active experiment contract.
- `requirements.txt`, `pyproject.toml`, `uv.lock` — minimal Python setup files.

Experiment data is kept inside this branch under `experiments/06_large_pde/data/`:

```text
experiments/06_large_pde/data/01_high_resolution_id01        # active high-resolution ID_01 experiment
experiments/06_large_pde/data/02_validation_06_24            # compact three-problem validation set
experiments/06_large_pde/data/03_validation_06_24_regenerated # compact regenerated validation set
experiments/06_large_pde/data/04_validation_06_24_g          # compact generator-side validation set
```

`references/code_example/` stays ignored because it is only a reference generator copy and is not active truth for this branch.

## Run

```bash
uv run --with-requirements requirements.txt python experiments/06_large_pde/run.py all \
  --config experiments/06_large_pde/config.example.yaml
```

LLM runs read keys from `.env` without printing them:

```bash
uv run --with-requirements requirements.txt python experiments/06_large_pde/run.py evolve \
  --config experiments/06_large_pde/config.example.yaml \
  --max-iterations 50
```

## Test

```bash
uv run --with-requirements requirements.txt python -m pytest -q
```
