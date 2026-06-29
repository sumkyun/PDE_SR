# Experiment 08: true f(t,x) GPU benchmark scaffold

Status: draft / integration scaffold

## Goal

Provide an isolated runtime and report surface for the true `f(t,x)` synthetic
benchmark. The benchmark is intended to compare GPU PyTorch fitting results for:

- oracle derivative inputs supplied by the synthetic generator, and
- raw `u,t,x` numerical derivative estimates computed from observed grids.

The primary identifiable target is `q(t,x) = gamma * f(t,x)` because the split
between `gamma` and `f` is scale-ambiguous when `alpha`, `beta`, `lambda`, and
`gamma` are treated as unknown.

## Scope boundary

This directory is for the `f(t,x)` benchmark only. Existing `f(x)` experiments
and datasets, including `ID_01` and `experiments/06_large_pde`, are explicitly
excluded as benchmark evidence for this experiment. They may be useful historical
references, but they are not substitutes for the new synthetic `f(t,x)` task.

## Environment setup

Create the isolated environment with:

```bash
bash experiments/08_fxt_gpu_benchmark/setup_env.sh
```

The script prefers `micromamba`, then `mamba`, then `conda`. It reads
`environment.yml`, which includes PyTorch with CUDA support (`pytorch-cuda`) plus
the repository requirements. If no conda-style package manager is present, the
script exits with a clear blocker instead of mutating the global Python install.

## Smoke report scaffold

After a future generator/fitter run writes metrics JSON, render a concise report:

```bash
python experiments/08_fxt_gpu_benchmark/write_smoke_report.py \
  --metrics-json experiments/08_fxt_gpu_benchmark/outputs/smoke_metrics.json \
  --output experiments/08_fxt_gpu_benchmark/SMOKE_REPORT.md
```

If the metrics JSON does not exist, the report writer emits a `not_run` template
that records required metrics and the benchmark boundary. This keeps environment
or GPU installation failures documentable without claiming benchmark results.

Required eventual metrics:

- device (`cuda` when available, otherwise documented fallback),
- oracle derivative `q(t,x)` NMSE,
- raw numerical derivative `q(t,x)` NMSE,
- fit time / iteration count,
- unknown scalar status for `alpha`, `beta`, `lambda`, and `gamma`, and
- an explicit statement that `ID_01` / `06_large_pde` `f(x)` benchmarks were not
  used as evidence.
