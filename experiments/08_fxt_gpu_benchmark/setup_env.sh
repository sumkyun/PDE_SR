#!/usr/bin/env bash
# Create or update the isolated GPU benchmark environment for experiments/08.
# Prefer micromamba when available; fall back to conda/mamba with the same file.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$HERE/environment.yml"
ENV_NAME="${PDESR_FXT_ENV_NAME:-pdesr-fxt-gpu-benchmark}"

if command -v micromamba >/dev/null 2>&1; then
  micromamba env create -f "$ENV_FILE" -n "$ENV_NAME" || micromamba env update -f "$ENV_FILE" -n "$ENV_NAME"
  echo "Activate with: micromamba activate $ENV_NAME"
elif command -v mamba >/dev/null 2>&1; then
  mamba env create -f "$ENV_FILE" -n "$ENV_NAME" || mamba env update -f "$ENV_FILE" -n "$ENV_NAME"
  echo "Activate with: mamba activate $ENV_NAME"
elif command -v conda >/dev/null 2>&1; then
  conda env create -f "$ENV_FILE" -n "$ENV_NAME" || conda env update -f "$ENV_FILE" -n "$ENV_NAME"
  echo "Activate with: conda activate $ENV_NAME"
else
  cat >&2 <<'EOF'
No micromamba, mamba, or conda executable was found.
Install one of them, then rerun this script. This task intentionally does not
install package managers or mutate a global Python environment.
EOF
  exit 127
fi
