# Heat f(x) vs f=0 visual comparison

This report samples 10 accepted `strict_v3_diverse` heat cases and compares the saved forced solution `U_f` against a regenerated same-IC/BC/PDE zero-forcing counterfactual `U_0`.

- Data root: `data/benchmarks/strict_v3_diverse_300x2/heat`
- Image window: full OOD trajectory, `t ∈ [0, 10]`.
- `U_f` and `U_0` panels use the same color scale per case.
- Numeric effect values are recomputed from `U_f` and regenerated `U_0`; they match the stored acceptance semantics.

## Numeric summary

| case | family | bucket | f_rms | effect_id | effect_ood | late_ood | final_ood | diff_rms_ood | max_abs_diff | image |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| HSTRICTV3D_GSTEPSMIX_0071 | smooth_step_combo | GSTEP/SMIX | 9.538 | 0.306 | 1.482 | 1.438 | 1.343 | 0.953 | 2.288 | [png](images/HSTRICTV3D_GSTEPSMIX_0071_uf_vs_u0.png) |
| HSTRICTV3D_GSQRTSMIX_0193 | sqrt_boundary_mix | GSQRT/SMIX | 7.077 | 0.378 | 1.391 | 1.341 | 1.259 | 0.640 | 1.679 | [png](images/HSTRICTV3D_GSQRTSMIX_0193_uf_vs_u0.png) |
| HSTRICTV3D_GENVFSLOC_0224 | localized_wave_packet | GENVF/SLOC | 11.662 | 0.324 | 1.700 | 1.679 | 1.565 | 0.624 | 1.550 | [png](images/HSTRICTV3D_GENVFSLOC_0224_uf_vs_u0.png) |
| HSTRICTV3D_GPRODSEDGE_0033 | product_poly_fourier | GPROD/SEDGE | 1.463 | 0.370 | 1.336 | 1.617 | 1.787 | 0.028 | 0.114 | [png](images/HSTRICTV3D_GPRODSEDGE_0033_uf_vs_u0.png) |
| HSTRICTV3D_GGAUSSLOC_0250 | gaussian_mixture | GGAUS/SLOC | 22.398 | 0.333 | 1.427 | 1.405 | 1.341 | 1.784 | 5.258 | [png](images/HSTRICTV3D_GGAUSSLOC_0250_uf_vs_u0.png) |
| HSTRICTV3D_GCOMPSMIX_0084 | nested_trig_modulation | GCOMP/SMIX | 13.898 | 0.337 | 1.363 | 1.454 | 1.449 | 0.488 | 1.494 | [png](images/HSTRICTV3D_GCOMPSMIX_0084_uf_vs_u0.png) |
| HSTRICTV3D_GFOURSMIX_0290 | fourier_combo | GFOUR/SMIX | 32.655 | 0.550 | 1.208 | 1.332 | 1.385 | 0.782 | 1.896 | [png](images/HSTRICTV3D_GFOURSMIX_0290_uf_vs_u0.png) |
| HSTRICTV3D_GRATSGLOB_0075 | rational_mixture | GRAT/SGLOB | 8.022 | 0.358 | 1.513 | 1.470 | 1.401 | 0.978 | 2.573 | [png](images/HSTRICTV3D_GRATSGLOB_0075_uf_vs_u0.png) |
| HSTRICTV3D_GBNDSEDGE_0288 | boundary_layer | GBND/SEDGE | 12.951 | 0.530 | 1.467 | 1.445 | 1.379 | 0.591 | 2.044 | [png](images/HSTRICTV3D_GBNDSEDGE_0288_uf_vs_u0.png) |
| HSTRICTV3D_GCHIRPSLOC_0153 | chirp_phase | GCHIRP/SLOC | 19.950 | 0.550 | 1.200 | 1.284 | 1.299 | 0.342 | 1.055 | [png](images/HSTRICTV3D_GCHIRPSLOC_0153_uf_vs_u0.png) |

## Visual comparisons

### HSTRICTV3D_GSTEPSMIX_0071 — smooth_step_combo (GSTEP/SMIX)

- f scale: `4.0`
- f RMS: `9.5380`
- effect_id / effect_ood / late_ood: `0.3056` / `1.4824` / `1.4382`
- OOD diff RMS / max abs diff: `0.9530` / `2.2878`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `5.55e-16`
- scaled `f(x)`: `(4)*((4.8270522)*(-1.1528377*(1/(1 + exp(-44.765202*(x - 0.52462753)))) + 0.51324779*(1/(1 + exp(-38.422173*(x - 0.61491542))))))`

![HSTRICTV3D_GSTEPSMIX_0071](images/HSTRICTV3D_GSTEPSMIX_0071_uf_vs_u0.png)

### HSTRICTV3D_GSQRTSMIX_0193 — sqrt_boundary_mix (GSQRT/SMIX)

- f scale: `4.0`
- f RMS: `7.0768`
- effect_id / effect_ood / late_ood: `0.3780` / `1.3907` / `1.3410`
- OOD diff RMS / max abs diff: `0.6399` / `1.6790`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `7.77e-16`
- scaled `f(x)`: `(4)*((7.8066256)*((0.2359883*sqrt(x + 0.001) + 1.0475619*sqrt(x + 0.001)*(x - 0.5))*sin(2*pi*x)))`

![HSTRICTV3D_GSQRTSMIX_0193](images/HSTRICTV3D_GSQRTSMIX_0193_uf_vs_u0.png)

### HSTRICTV3D_GENVFSLOC_0224 — localized_wave_packet (GENVF/SLOC)

- f scale: `8.0`
- f RMS: `11.6625`
- effect_id / effect_ood / late_ood: `0.3240` / `1.7003` / `1.6787`
- OOD diff RMS / max abs diff: `0.6239` / `1.5500`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `5.00e-16`
- scaled `f(x)`: `(8)*((550.39697)*(1.2743001*exp(-((x - 0.35500475)/0.12671536)**2)*(x - 0.35500475)**2*sin(7*pi*x)))`

![HSTRICTV3D_GENVFSLOC_0224](images/HSTRICTV3D_GENVFSLOC_0224_uf_vs_u0.png)

### HSTRICTV3D_GPRODSEDGE_0033 — product_poly_fourier (GPROD/SEDGE)

- f scale: `4.0`
- f RMS: `1.4630`
- effect_id / effect_ood / late_ood: `0.3696` / `1.3359` / `1.6167`
- OOD diff RMS / max abs diff: `0.0279` / `0.1136`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `5.27e-16`
- scaled `f(x)`: `(4)*((390.18789)*((sqrt(x + 0.001)*sqrt(1 - x + 0.001))*(0.63090742*(x - 0.5)**4)*(-0.5082049*cos(5*pi*x))))`

![HSTRICTV3D_GPRODSEDGE_0033](images/HSTRICTV3D_GPRODSEDGE_0033_uf_vs_u0.png)

### HSTRICTV3D_GGAUSSLOC_0250 — gaussian_mixture (GGAUS/SLOC)

- f scale: `16.0`
- f RMS: `22.3980`
- effect_id / effect_ood / late_ood: `0.3327` / `1.4269` / `1.4052`
- OOD diff RMS / max abs diff: `1.7836` / `5.2581`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `2.22e-16`
- scaled `f(x)`: `(16)*((2.9581273)*(-1.235409*exp(-((x - 0.89637664)/0.1224428)**2)))`

![HSTRICTV3D_GGAUSSLOC_0250](images/HSTRICTV3D_GGAUSSLOC_0250_uf_vs_u0.png)

### HSTRICTV3D_GCOMPSMIX_0084 — nested_trig_modulation (GCOMP/SMIX)

- f scale: `8.0`
- f RMS: `13.8983`
- effect_id / effect_ood / late_ood: `0.3373` / `1.3631` / `1.4540`
- OOD diff RMS / max abs diff: `0.4881` / `1.4940`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `5.55e-16`
- scaled `f(x)`: `(8)*((1.2470643)*((-1.9234475*sin(6*pi*x + 0.3125208*cos(5*pi*x))) + 0.52664878*(x - 0.5)**2))`

![HSTRICTV3D_GCOMPSMIX_0084](images/HSTRICTV3D_GCOMPSMIX_0084_uf_vs_u0.png)

### HSTRICTV3D_GFOURSMIX_0290 — fourier_combo (GFOUR/SMIX)

- f scale: `16.0`
- f RMS: `32.6554`
- effect_id / effect_ood / late_ood: `0.5502` / `1.2081` / `1.3318`
- OOD diff RMS / max abs diff: `0.7824` / `1.8957`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `5.55e-16`
- scaled `f(x)`: `(16)*((1.5858436)*(-1.093983*cos(3*pi*x) + 0.36464514*cos(11*pi*x) + 1.400154*sin(5*pi*x)))`

![HSTRICTV3D_GFOURSMIX_0290](images/HSTRICTV3D_GFOURSMIX_0290_uf_vs_u0.png)

### HSTRICTV3D_GRATSGLOB_0075 — rational_mixture (GRAT/SGLOB)

- f scale: `4.0`
- f RMS: `8.0221`
- effect_id / effect_ood / late_ood: `0.3577` / `1.5129` / `1.4704`
- OOD diff RMS / max abs diff: `0.9775` / `2.5726`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `8.33e-16`
- scaled `f(x)`: `(4)*((1.1244755)*(0.78272498/(1 + 93.050409*(x - 0.6219021)**2) + 1.2944851/(1 + 41.406489*(x - 0.44171716)**2) + 2.1604964/(1 + 7.4552464*(x - 0.32273785)**2) - 1.1999675/(1 + 12.994157*(x - 0.69756595)**2)))`

![HSTRICTV3D_GRATSGLOB_0075](images/HSTRICTV3D_GRATSGLOB_0075_uf_vs_u0.png)

### HSTRICTV3D_GBNDSEDGE_0288 — boundary_layer (GBND/SEDGE)

- f scale: `16.0`
- f RMS: `12.9514`
- effect_id / effect_ood / late_ood: `0.5300` / `1.4670` / `1.4446`
- OOD diff RMS / max abs diff: `0.5910` / `2.0442`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `2.78e-16`
- scaled `f(x)`: `(16)*((2.2970337)*(2.0803806*exp(-((1 - x)/0.054893282)**2)*cos(2*pi*x)))`

![HSTRICTV3D_GBNDSEDGE_0288](images/HSTRICTV3D_GBNDSEDGE_0288_uf_vs_u0.png)

### HSTRICTV3D_GCHIRPSLOC_0153 — chirp_phase (GCHIRP/SLOC)

- f scale: `8.0`
- f RMS: `19.9502`
- effect_id / effect_ood / late_ood: `0.5502` / `1.1998` / `1.2843`
- OOD diff RMS / max abs diff: `0.3424` / `1.0545`
- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `6.66e-16`
- scaled `f(x)`: `(8)*((15.282115)*(exp(-((x - 0.49607999)/0.15007987)**2)*(-0.52755635*cos(pi*(3*x + 3.3373251*x**2)))))`

![HSTRICTV3D_GCHIRPSLOC_0153](images/HSTRICTV3D_GCHIRPSLOC_0153_uf_vs_u0.png)

## Files

- `heat_counterfactual_visual_compare_rows.csv`: row-level numeric values.
- `heat_counterfactual_visual_compare_rows.json`: same values plus formulas.
- `images/*.png`: visual comparisons.
