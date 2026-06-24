# PDESR large PDE experiment

This branch is intentionally reduced to the current experiment only.

## Kept scope

- `experiments/06_large_pde/` — experiment code, config, plan, manifest, and ignored local data/output locations.
- `tests/test_large_pde_adapter.py` — regression tests for the active experiment contract.
- `requirements.txt`, `pyproject.toml`, `uv.lock` — minimal Python setup files.

Large/canonical data is not committed. The active local data path is referenced by
`experiments/06_large_pde/dataset_manifest.yaml` and defaults to:

```text
experiments/06_large_pde/datas/data_1
```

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
