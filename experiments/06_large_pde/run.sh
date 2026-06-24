#!/usr/bin/env bash
set -euo pipefail

uv run --python /usr/bin/python3 --with-requirements requirements.txt \
  python experiments/06_large_pde/run.py all \
  --config experiments/06_large_pde/config.example.yaml
