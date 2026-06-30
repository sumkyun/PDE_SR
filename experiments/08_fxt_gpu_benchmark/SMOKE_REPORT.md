<!-- markdownlint-disable MD013 MD060 -->

# f(t,x) GPU benchmark smoke report

Status: smoke_pass

## Benchmark boundary

- Target: true synthetic `f(t,x)` benchmark only.
- PDE form: `u_t = alpha*u_xx + beta*u + q(t,x)`, with `q(t,x) = gamma * f(t,x)`.
- Unknowns: `alpha`, `beta`, `lambda`, and `gamma` are treated as unknown; `gamma` and `f` are scale-ambiguous, so the primary scored target is `q(t,x)`.
- Excluded / not used as benchmark evidence: `ID_01` and `experiments/06_large_pde` historical `f(x)` assets.
- Acceptance criteria: both oracle derivative and raw `u,t,x` finite-difference arms must report q-NMSE; summaries must carry `does_not_use_existing_benchmarks=true` and the explicit exclusion list.

## Environment / device evidence

- Metrics JSON: `experiments/08_fxt_gpu_benchmark/reports/leader_gpu_smoke.json`.
- Reproducible CPU/auto smoke JSON path: `experiments/08_fxt_gpu_benchmark/reports/smoke_report.json`.
- Dataset provenance artifacts: `experiments/08_fxt_gpu_benchmark/datasets/poly_even_modes.{npz,json}` and `experiments/08_fxt_gpu_benchmark/datasets/oscillatory_even_modes.{npz,json}`.
- Torch available: `True`.
- CUDA used by smoke: `True`.
- Leader CUDA check: `torch 2.11.0+cu128`, device0 `NVIDIA RTX A6000`.
- Summary q-NMSE: max `0.00961279`, median `0.0032216`, result_count `4`.

## Main metrics

| case | derivatives | device | alpha_err | beta_err | lambda_err | q_nmse | q_coeff_rel_err | PDE RMSE | boundary RMSE | top-term match |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| poly_even_modes | oracle | cuda | 0.00039536 | 0.0618812 | 2.22045e-16 | 0.00643658 | 0.0762444 | 3.14481e-06 | 1.45912e-16 | 8/8 |
| poly_even_modes | raw_fd | cuda | 0.000828099 | 0.0758684 | 0.000391423 | 0.00961279 | 0.0925499 | 3.0837e-06 | 0.00041423 | 8/8 |
| oscillatory_even_modes | oracle | cuda | 1.99699e-06 | 0.000403965 | 1.22125e-15 | 7.02975e-07 | 0.0227541 | 7.59132e-07 | 2.05444e-16 | 7/7 |
| oscillatory_even_modes | raw_fd | cuda | 0.000131131 | 0.000462823 | 0.00939969 | 6.60919e-06 | 0.0229053 | 7.59731e-07 | 0.00159181 | 7/7 |

## Term/support interpretation

- The fitted q dictionary is over-complete: `robin_poly` truth is represented in the fitted basis as `one`, `x`, and `x2` pieces.
- Therefore term matching is reported as top-term support overlap, not exact symbolic recovery of the compact generator expression.

- `poly_even_modes` / `oracle`: top support `8/8`; top fitted terms: `one*x=0.3179`, `one*one=0.3163`, `t*sin2=-0.1824`, `one*x2=-0.1282`, `t*one=0.1036`, `t*x=0.1014`; missing among true top: none.
- `poly_even_modes` / `raw_fd`: top support `8/8`; top fitted terms: `one*x=0.3128`, `one*one=0.311`, `t*sin2=-0.1824`, `one*x2=-0.1262`, `t*one=0.09997`, `t*x=0.09751`; missing among true top: none.
- `oscillatory_even_modes` / `oracle`: top support `7/7`; top fitted terms: `one*cos4=0.25`, `t2*one=-0.2208`, `t2*x=-0.2151`, `t*cos4=0.09986`, `sin2pi_t*sin2=0.09`, `cos2pi_t*cos2=-0.07005`; missing among true top: none.
- `oscillatory_even_modes` / `raw_fd`: top support `7/7`; top fitted terms: `one*cos4=0.2505`, `t2*one=-0.2208`, `t2*x=-0.2151`, `t*cos4=0.1001`, `sin2pi_t*sin2=0.08944`, `cos2pi_t*cos2=-0.06961`; missing among true top: none.

## Oracle vs raw u,t,x derivatives

- `oracle` uses generator-provided analytic derivatives to isolate fitter behavior.
- `raw_fd` starts from observed `u,t,x` and computes finite-difference `u_t`, `u_xx`, and boundary derivatives after loading; it is the post-hoc numerical derivative comparison requested for raw inputs.
- In this smoke, raw finite differences stayed close to oracle on q-NMSE, but lambda boundary error is visibly larger for `oscillatory_even_modes` because boundary derivatives are numerically estimated.

## Reasoning / leakage notes

- No LLM reasoning loop is used in this benchmark smoke; the reported equation recovery is deterministic least-squares fitting plus held-out metric computation, not a claimed chain-of-thought result.
- Synthetic truth (`alpha`, `beta`, `lambda`, `q_terms`, `q`) is used to generate data and compute evaluation metrics. The fitter design matrix uses observed fields/derivatives and the candidate q basis; truth coefficients are not supplied as fit labels.
- `gamma` is intentionally not separately scored because `gamma*f(t,x)` has scale non-identifiability without an external normalization. The report scores identifiable `q(t,x)` first.
- The benchmark explicitly excludes historical `f(x)` data (`ID_01`, `experiments/06_large_pde`) to avoid leakage from the old benchmark definition.

## Commands verified

```bash
.conda-envs/pdesr-fxt-gpu/bin/python -m pytest experiments/08_fxt_gpu_benchmark tests/test_fxt_benchmark.py tests/test_fxt_gpu_benchmark_scaffold.py -q
.conda-envs/pdesr-fxt-gpu/bin/python -m compileall -q experiments/08_fxt_gpu_benchmark tests/test_fxt_benchmark.py tests/test_fxt_gpu_benchmark_scaffold.py
.conda-envs/pdesr-fxt-gpu/bin/ruff check experiments/08_fxt_gpu_benchmark tests/test_fxt_benchmark.py tests/test_fxt_gpu_benchmark_scaffold.py
CUDA_VISIBLE_DEVICES=0 .conda-envs/pdesr-fxt-gpu/bin/python experiments/08_fxt_gpu_benchmark/run_smoke.py --device auto --nt 33 --nx 65 --output experiments/08_fxt_gpu_benchmark/reports/leader_gpu_smoke.json --dataset-dir experiments/08_fxt_gpu_benchmark/datasets
```
