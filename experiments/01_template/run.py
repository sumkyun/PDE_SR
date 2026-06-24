"""Experiment-local entrypoint placeholder.

Copy this template directory to ``experiments/<experiment_slug>/`` and replace
this file with the concrete experiment driver. Experiment-local code is allowed
when it improves reproducibility; reusable, stable code may still be promoted to
``src/pdesr/`` in a separate refactor.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run <experiment_slug> experiment")
    parser.add_argument("--config", default="config.yaml", help="Path to experiment config")
    args = parser.parse_args()
    config_path = Path(args.config)
    raise SystemExit(
        f"Template placeholder: implement this experiment driver. Config: {config_path}"
    )


if __name__ == "__main__":
    main()
