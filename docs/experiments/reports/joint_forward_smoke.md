# joint_forward Smoke Report

Status: short LLM-free fitter smoke generated from `experiments/07_joint_pde_parameter_discovery/run_smoke.py`.

Problem: `ID_01`  
Source mode: `source_only`

## Metrics

- `source_h_nmse`: 3.368773e-02
- `u_mse_train`: 5.600405e-07
- `u_mse_ood`: 3.037973e-04
- `alpha`: 9.964196e-03 (truth 0.01)
- `beta`: 4.210777e-05 (truth 0.03)
- `lambda`: 9.999997e-01 (truth 1.0)
- `g`: 1.393256e+00
- `identifiability_status`: `{'source': 'optimizer_failed', 'alpha': 'optimizer_failed', 'beta': 'optimizer_failed', 'lambda': 'optimizer_failed', 'g': 'optimizer_failed'}`
- `optimizer_status.outer_success`: `False`
- `optimizer_status.outer_message`: `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`

## Interpretation

This smoke verifies the new evaluator path runs and records recovered-scalar/source metadata. It does **not** claim unique scalar recovery: with the short optimizer budget used here, the run is explicitly marked `optimizer_failed` while still producing finite forward-fit metrics.

Caveat: the first slice recovers `h(x)=γf(x)`. A separate `γ`/`f` amplitude split is non-unique unless an explicit normalization/prior is configured.
