"""Run the f(t,x) GPU-aware benchmark smoke experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from fxt_benchmark import default_cases, run_benchmark, write_datasets, write_report  # noqa: E402


def _artifact_label(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(EXPERIMENT_DIR))
    except ValueError:
        return str(resolved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(EXPERIMENT_DIR / "reports" / "smoke_report.json"))
    parser.add_argument("--dataset-dir", default=str(EXPERIMENT_DIR / "datasets"))
    parser.add_argument("--nt", type=int, default=41)
    parser.add_argument("--nx", type=int, default=51)
    parser.add_argument("--ridge-q", type=float, default=1e-6)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--skip-dataset-write", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(nt=args.nt, nx=args.nx, ridge_q=args.ridge_q, prefer_device=args.device)
    if not args.skip_dataset_write:
        dataset_paths = write_datasets(default_cases(nt=args.nt, nx=args.nx), Path(args.dataset_dir))
        report["dataset_artifacts"] = [_artifact_label(path) for path in dataset_paths]
    else:
        report["dataset_artifacts"] = []
    write_report(report, Path(args.output))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
