# Derivative-source ablation smoke

Problem: `ID_01`
Harness equation kind: `heat`

## Arms

| arm | derivative_source | parameter_source | metric/status |
|---|---|---|---|
| `precomputed_residual_dataset` | `precomputed_residual_dataset` | `oracle_metadata` | `0.0` |
| `posthoc_fd_derivatives_only` | `posthoc_fd_derivatives_only` | `none` | `ok` |
| `posthoc_fd_oracle_residual` | `posthoc_fd_oracle_residual` | `oracle_metadata` | `1.549555001505112e-20` |
| `posthoc_smoothed_fd_oracle_residual` | `posthoc_smoothed_fd_oracle_residual` | `oracle_metadata` | `1.9249710559996753` |
| `forward_none` | `forward_none` | `oracle_metadata` | `baseline_label_only` |
| `joint_forward_none` | `joint_forward_none` | `fitted` | `0.033687731526369245` |

## Key metrics

```json
{
  "posthoc_fd_oracle_f_nmse_vs_precomputed_residual_dataset": 1.549555001505112e-20,
  "posthoc_smoothed_fd_oracle_f_nmse_vs_precomputed_residual_dataset": 1.9249710559996753,
  "smoothing_status": "no_improvement",
  "g_mean_posthoc_fd_oracle": 1.3907530303030289,
  "g_truth_mean": 1.43526,
  "alpha_abs_error": null,
  "beta_abs_error": null,
  "lambda_abs_error": null
}
```

Strict arm reads only `(ts, xs, U)`; oracle metadata and SR comparison are evaluator-only after strict outputs are frozen.
