# f(t,x) GPU benchmark fitter (task G002)

This task-2 slice implements the fitter/metrics arm for true time-dependent
forcing benchmarks. It estimates heat-PDE scalars and the identifiable source

```text
q(t,x) = gamma * f(t,x)
```

for two derivative sources:

- `oracle`: solver/precomputed derivatives supplied by the synthetic generator.
- `raw_fd`: finite differences recomputed only from observed `u,t,x` grids.

`q_nmse` is the primary source metric because `gamma` and `f` are scale
ambiguous unless a later benchmark policy fixes one of them.

## Generator contract

`fxt_benchmark.py` accepts a worker-1 generator case as a mapping/dataclass with:

- `ts`, `xs`, `u`/`U`
- `q_truth`/`q`/`gamma_f`
- `oracle_time_derivative` or `oracle_derivatives.time_derivative`
- `oracle_u_xx` or `oracle_derivatives.u_xx`
- `truth.alpha`, `truth.beta`, optional `truth.lambda`
- optional boundary arrays: `g_left`, `g_right`, `oracle_ux_left`, `oracle_ux_right`

It also tries same-directory generator modules named `synthetic_generator`,
`generate_fxt_dataset`, or `generator` with functions such as
`make_task2_smoke_case()` or `make_synthetic_case()`.

## Run

```bash
python3 experiments/08_fxt_gpu_benchmark/run_torch_fitter.py \
  --output experiments/08_fxt_gpu_benchmark/outputs/task2_smoke_metrics.json
```

The backend is `auto`: PyTorch CUDA when available, PyTorch CPU otherwise. If
PyTorch is not installed, the script uses a NumPy fallback so local smoke checks
still validate the math and schema; production GPU runs should install torch and
may force `--backend torch --device cuda`.
