# Experiment 08 — true f(t,x) GPU benchmark

This benchmark is a clean synthetic `f(t,x)` / `q(t,x)` experiment. It does **not**
reuse the legacy `ID_01` f(x) case or `experiments/06_large_pde` benchmark.

## PDE and identifiability policy

Generated cases satisfy

```text
u_t = alpha*u_xx + beta*u + q(t,x)
q(t,x) = gamma*f(t,x)
```

`alpha`, `beta`, `gamma`, and Robin `lambda` are treated as unknown by the
fitter. Because `gamma` and `f(t,x)` have scale ambiguity, the primary recovery
metric is `q(t,x)=gamma*f(t,x)` NMSE. Reports explicitly avoid claiming a unique
`gamma`/`f` split.

## What is included

- `fxt_benchmark.py` — deterministic analytic dataset generator, oracle/raw
  derivative arms, GPU-aware torch least-squares fitter, NumPy fallback, and
  q-primary metrics.
- `run_smoke.py` — writes compact synthetic datasets and a JSON smoke report.
- `environment.yml` and `setup_micromamba.sh` — conda/micromamba-style isolated
  environment setup with PyTorch CUDA.
- `tests/test_fxt_benchmark.py` — experiment-local regression tests that run
  without torch by exercising the NumPy fallback.
- `datasets/` and `reports/` — smoke artifacts from the current local run.

## Setup

```bash
cd experiments/08_fxt_gpu_benchmark
./setup_micromamba.sh
micromamba run -n pdesr-fxt-gpu-benchmark python run_smoke.py --device auto
```

When torch with CUDA is available, `run_smoke.py --device auto` uses CUDA. If
torch is absent, the benchmark records `numpy_lstsq_fallback` and
`cpu_fallback_torch_unavailable` in the report so CPU smoke verification remains
reproducible.

## Local smoke commands

From the repository root:

```bash
python3 experiments/08_fxt_gpu_benchmark/run_smoke.py
python3 -m unittest discover -s experiments/08_fxt_gpu_benchmark/tests -v
python3 -m compileall experiments/08_fxt_gpu_benchmark
```

The generated report includes alpha/beta/lambda absolute errors, q(t,x) NMSE,
PDE residual RMSE, boundary residual RMSE, q coefficient diagnostics, backend,
and device.
