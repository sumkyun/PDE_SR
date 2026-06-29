#!/usr/bin/env bash
set -euo pipefail

# Create/update the isolated benchmark environment.  This script intentionally
# does not mutate the repository's base environment.
ENV_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/environment.yml"
micromamba create -y -f "$ENV_FILE" || micromamba env update -y -f "$ENV_FILE"
micromamba run -n pdesr-fxt-gpu-benchmark python - <<'PY'
import torch
print({'torch': torch.__version__, 'cuda_available': torch.cuda.is_available()})
PY
