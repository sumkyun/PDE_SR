# Heat symbol/parameter match diagnostic

This diagnostic ignores NMSE and correlation. It checks only whether the proposal expression contains matching primitive symbols and near-matching internal symbolic parameters.

Linear amplitude coefficients are not scored here because the blind dictionary proposal often uses extra basis atoms; direct coefficient comparison is only meaningful after the symbolic basis is aligned.

## Tolerances

- linear_amplitude_coefficients: `not compared; dictionary proposals can use different extra bases`
- trig_frequency: `exact integer/floating equality`
- trig_phase_abs: `0.15`
- gaussian_center_abs: `0.06`
- gaussian_sigma_ratio: `1.75`
- boundary_sigma_ratio: `1.75`
- rational_center_abs: `0.06`
- rational_width_ratio: `2.0`
- step_center_abs: `0.06`
- step_sharpness_ratio: `2.0`
- polynomial_center_abs: `0.1`
- sqrt_kind: `exact`

## Summary

- Rows checked: 300
- Status counts: `{'partial_parameter_match': 19, 'symbol_or_parameter_miss': 123, 'symbols_present_params_miss': 121, 'true_params_match_with_extra_atoms': 37}`
- All true symbol classes present: 158 / 300
- All true parameter atoms matched: 37 / 300
- Clean exact-ish symbol+parameter match with no extra proposal atoms: 0 / 300
- Rows with extra proposal atoms: 300 / 300
- Extra proposal atoms total: 3214
- Extra proposal atoms median per row: 11.0
- Atom parameter recall = 1.0: 37 / 300
- Atom parameter recall >= 0.8: 37 / 300
- Atom parameter recall >= 0.5: 89 / 300
- Symbol-class recall = 1.0: 158 / 300
- Symbol-class recall >= 0.8: 158 / 300
- Symbol-class recall >= 0.5: 232 / 300

## By atom class

| atom class | true atoms | matched atoms | recall |
| --- | ---: | ---: | ---: |
| boundary | 19 | 13 | 0.684 |
| chirp | 14 | 0 | 0.000 |
| gaussian | 154 | 62 | 0.403 |
| nested_trig | 23 | 0 | 0.000 |
| polynomial | 131 | 3 | 0.023 |
| rational | 111 | 27 | 0.243 |
| sqrt | 32 | 0 | 0.000 |
| step | 107 | 24 | 0.224 |
| trig | 291 | 117 | 0.402 |

## By family

| family | status counts |
| --- | --- |
| boundary_layer | `{'true_params_match_with_extra_atoms': 4, 'symbols_present_params_miss': 3, 'partial_parameter_match': 3, 'symbol_or_parameter_miss': 2}` |
| chirp_phase | `{'symbols_present_params_miss': 8, 'partial_parameter_match': 3, 'symbol_or_parameter_miss': 3}` |
| fourier_combo | `{'symbols_present_params_miss': 18, 'true_params_match_with_extra_atoms': 10}` |
| gaussian_mixture | `{'symbol_or_parameter_miss': 8, 'symbols_present_params_miss': 20, 'true_params_match_with_extra_atoms': 4, 'partial_parameter_match': 1}` |
| localized_wave_packet | `{'true_params_match_with_extra_atoms': 7, 'partial_parameter_match': 7, 'symbols_present_params_miss': 1, 'symbol_or_parameter_miss': 11}` |
| multiscale_hybrid | `{'symbols_present_params_miss': 19, 'symbol_or_parameter_miss': 15, 'partial_parameter_match': 1}` |
| nested_trig_modulation | `{'symbol_or_parameter_miss': 23}` |
| poly_centered | `{'symbols_present_params_miss': 8, 'symbol_or_parameter_miss': 6}` |
| product_poly_fourier | `{'symbol_or_parameter_miss': 17, 'partial_parameter_match': 2, 'symbols_present_params_miss': 1}` |
| rational_mixture | `{'symbols_present_params_miss': 22, 'true_params_match_with_extra_atoms': 8, 'symbol_or_parameter_miss': 5}` |
| smooth_step_combo | `{'symbols_present_params_miss': 21, 'symbol_or_parameter_miss': 16, 'true_params_match_with_extra_atoms': 4}` |
| sqrt_boundary_mix | `{'symbol_or_parameter_miss': 17, 'partial_parameter_match': 2}` |

## Worst 30 rows

| name | family | status | atom recall | symbol recall | missing symbol classes | missing atoms |
| --- | --- | --- | ---: | ---: | --- | --- |
| HSTRICTV3D_GSQRTSGLOB_0002 | sqrt_boundary_mix | symbol_or_parameter_miss | 0.00 | 0.00 | sqrt | sqrt(kind=both) ; sqrt(kind=left) |
| HSTRICTV3D_GSTEPSLOC_0006 | smooth_step_combo | symbol_or_parameter_miss | 0.00 | 0.00 | step | step(center=0.30146649,sharpness=38.294118) ; step(center=0.50215096,sharpness=44.364988) |
| HSTRICTV3D_GCOMPSGLOB_0008 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig | nested_trig(outer_fn=sin,outer_k=5.0,inner_amp=0.78959863,inner_fn=cos,inner_k=1.0) |
| HSTRICTV3D_GCOMPSMIX_0010 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig,polynomial | nested_trig(outer_fn=sin,outer_k=6.0,inner_amp=0.20412115,inner_fn=cos,inner_k=4.0) ; polynomial(center=0.5,power=2.0) |
| HSTRICTV3D_GSQRTSGLOB_0019 | sqrt_boundary_mix | symbol_or_parameter_miss | 0.00 | 0.00 | sqrt | sqrt(kind=right) |
| HSTRICTV3D_GPOLYSEDGE_0020 | poly_centered | symbol_or_parameter_miss | 0.00 | 0.00 | polynomial | polynomial(center=0.5,power=4.0) ; polynomial(center=0.5,power=7.0) |
| HSTRICTV3D_GCOMPSMIX_0025 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig,polynomial | nested_trig(outer_fn=sin,outer_k=7.0,inner_amp=0.74296723,inner_fn=sin,inner_k=7.0) ; polynomial(center=0.5,power=2.0) |
| HSTRICTV3D_GCOMPSGLOB_0036 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig | nested_trig(outer_fn=sin,outer_k=2.0,inner_amp=1.0429537,inner_fn=cos,inner_k=2.0) |
| HSTRICTV3D_GPOLYSGLOB_0037 | poly_centered | symbol_or_parameter_miss | 0.00 | 0.00 | polynomial | polynomial(center=0.5,power=2.0) ; polynomial(center=0.5,power=3.0) ; polynomial(center=0.5,power=7.0) ; polynomial(center=0.5,power=1.0) |
| HSTRICTV3D_GCOMPSMIX_0051 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig | nested_trig(outer_fn=cos,outer_k=3.0,inner_amp=0.60769464,inner_fn=cos,inner_k=5.0) |
| HSTRICTV3D_GSTEPSMIX_0055 | smooth_step_combo | symbol_or_parameter_miss | 0.00 | 0.00 | step | step(center=0.28373097,sharpness=44.959016) ; step(center=0.65396299,sharpness=52.901505) |
| HSTRICTV3D_GSQRTSGLOB_0061 | sqrt_boundary_mix | symbol_or_parameter_miss | 0.00 | 0.00 | sqrt | sqrt(kind=both) ; sqrt(kind=left) |
| HSTRICTV3D_GRATSMIX_0068 | rational_mixture | symbol_or_parameter_miss | 0.00 | 0.00 | rational | rational(width=8.0340264,center=0.20695708) ; rational(width=120.78444,center=0.69583094) ; rational(width=113.07547,center=0.8397368) ; rational(width=42.401569,center=0.56202125) |
| HSTRICTV3D_GPOLYSMIX_0077 | poly_centered | symbol_or_parameter_miss | 0.00 | 0.00 | polynomial | polynomial(center=0.5,power=2.0) ; polynomial(center=0.5,power=4.0) ; polynomial(center=0.5,power=5.0) ; polynomial(center=0.5,power=1.0) |
| HSTRICTV3D_GRATSLOC_0081 | rational_mixture | symbol_or_parameter_miss | 0.00 | 0.00 | rational | rational(width=126.36938,center=0.39847292) ; rational(width=39.380457,center=0.16611604) |
| HSTRICTV3D_GCOMPSMIX_0084 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig,polynomial | nested_trig(outer_fn=sin,outer_k=6.0,inner_amp=0.3125208,inner_fn=cos,inner_k=5.0) ; polynomial(center=0.5,power=2.0) |
| HSTRICTV3D_GCOMPSMIX_0085 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig | nested_trig(outer_fn=sin,outer_k=8.0,inner_amp=0.28530533,inner_fn=sin,inner_k=1.0) |
| HSTRICTV3D_GSTEPSLOC_0095 | smooth_step_combo | symbol_or_parameter_miss | 0.00 | 0.00 | step | step(center=0.68512309,sharpness=26.718382) ; step(center=0.79491838,sharpness=43.363979) |
| HSTRICTV3D_GSTEPSMIX_0096 | smooth_step_combo | symbol_or_parameter_miss | 0.00 | 0.00 | step | step(center=0.33002378,sharpness=57.617427) ; step(center=0.79428173,sharpness=27.414398) |
| HSTRICTV3D_GPOLYSEDGE_0099 | poly_centered | symbol_or_parameter_miss | 0.00 | 0.00 | polynomial | polynomial(center=0.5,power=5.0) ; polynomial(center=0.5,power=6.0) |
| HSTRICTV3D_GSTEPSLOC_0111 | smooth_step_combo | symbol_or_parameter_miss | 0.00 | 0.00 | step | step(center=0.65112238,sharpness=30.925833) ; step(center=0.74118906,sharpness=9.5963664) |
| HSTRICTV3D_GCOMPSGLOB_0124 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig | nested_trig(outer_fn=sin,outer_k=4.0,inner_amp=0.77061117,inner_fn=cos,inner_k=5.0) |
| HSTRICTV3D_GSTEPSLOC_0125 | smooth_step_combo | symbol_or_parameter_miss | 0.00 | 0.00 | step | step(center=0.21208486,sharpness=29.839787) ; step(center=0.26794554,sharpness=37.320456) |
| HSTRICTV3D_GRATSGLOB_0126 | rational_mixture | symbol_or_parameter_miss | 0.00 | 0.00 | rational | rational(width=20.684134,center=0.43536815) ; rational(width=8.2575365,center=0.25084069) ; rational(width=89.909986,center=0.39186887) |
| HSTRICTV3D_GCOMPSGLOB_0128 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig | nested_trig(outer_fn=sin,outer_k=2.0,inner_amp=0.21471246,inner_fn=cos,inner_k=4.0) |
| HSTRICTV3D_GBNDSEDGE_0129 | boundary_layer | symbol_or_parameter_miss | 0.00 | 0.00 | boundary | boundary(side=right,sigma=0.22643403) |
| HSTRICTV3D_GCOMPSMIX_0132 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig,polynomial | nested_trig(outer_fn=cos,outer_k=6.0,inner_amp=0.18087585,inner_fn=sin,inner_k=2.0) ; polynomial(center=0.5,power=2.0) |
| HSTRICTV3D_GSTEPSMIX_0133 | smooth_step_combo | symbol_or_parameter_miss | 0.00 | 0.00 | step | step(center=0.23100143,sharpness=15.228635) ; step(center=0.51838868,sharpness=65.079261) |
| HSTRICTV3D_GCOMPSGLOB_0150 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig | nested_trig(outer_fn=sin,outer_k=2.0,inner_amp=0.63399021,inner_fn=cos,inner_k=8.0) |
| HSTRICTV3D_GCOMPSMIX_0152 | nested_trig_modulation | symbol_or_parameter_miss | 0.00 | 0.00 | nested_trig,polynomial | nested_trig(outer_fn=sin,outer_k=7.0,inner_amp=1.0094031,inner_fn=sin,inner_k=2.0) ; polynomial(center=0.5,power=2.0) |

## Row-level files

- `heat_symbol_parameter_rows.csv`: all row-level symbol/parameter matches and misses.
- `heat_symbol_parameter_rows.json`: same content with parsed atom JSON.
