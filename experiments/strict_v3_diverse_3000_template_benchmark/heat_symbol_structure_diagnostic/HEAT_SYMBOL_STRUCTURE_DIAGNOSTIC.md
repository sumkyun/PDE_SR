# Heat symbol/structure diagnostic

This compares each true heat forcing formula against the blind dictionary proposal used in the heat recovery audit.

Important: this is not an LLM formula-match score. It is a per-case diagnostic for whether the recovered proposal uses similar primitive symbols and broad structure.

## Summary

- Rows checked: 300
- Top-k dictionary terms per row: 12
- Status counts: `{'partial_structure': 72, 'shape_ok_structure_miss': 29, 'strong_symbolic_structure': 192, 'structure_ok_symbol_partial': 7}`
- Full required-structure recall: 203 / 300
- Required-structure recall >= 0.5: 271 / 300
- Full symbol recall: 194 / 300
- Symbol recall >= 0.8: 250 / 300
- Symbol recall >= 0.5: 296 / 300
- Dictionary corr quantiles: `{'min': 0.7567884657184318, 'p10': 0.948144386627197, 'median': 0.9981035235765229, 'p90': 0.9999991283001828, 'max': 1.0}`
- Dictionary NMSE quantiles: `{'min': 6.041749781699332e-18, 'p10': 1.0348726437386996e-06, 'median': 0.0026005355592789315, 'p90': 0.09277917980869127, 'max': 0.38544270985696133}`
- Missing required feature counts: `{'boundary': 5, 'chirp': 6, 'fourier': 2, 'multiscale': 35, 'nested_trig': 23, 'rational': 13, 'sqrt': 22, 'step': 5}`

## By family

| family | status counts |
| --- | --- |
| boundary_layer | `{'strong_symbolic_structure': 7, 'partial_structure': 3, 'shape_ok_structure_miss': 2}` |
| chirp_phase | `{'strong_symbolic_structure': 8, 'partial_structure': 6}` |
| fourier_combo | `{'strong_symbolic_structure': 22, 'partial_structure': 3, 'structure_ok_symbol_partial': 3}` |
| gaussian_mixture | `{'strong_symbolic_structure': 33}` |
| localized_wave_packet | `{'strong_symbolic_structure': 26}` |
| multiscale_hybrid | `{'partial_structure': 22, 'shape_ok_structure_miss': 13}` |
| nested_trig_modulation | `{'partial_structure': 23}` |
| poly_centered | `{'strong_symbolic_structure': 14}` |
| product_poly_fourier | `{'strong_symbolic_structure': 16, 'partial_structure': 4}` |
| rational_mixture | `{'strong_symbolic_structure': 30, 'shape_ok_structure_miss': 5}` |
| smooth_step_combo | `{'structure_ok_symbol_partial': 4, 'strong_symbolic_structure': 36, 'shape_ok_structure_miss': 1}` |
| sqrt_boundary_mix | `{'shape_ok_structure_miss': 8, 'partial_structure': 11}` |

## Weakest 20 rows

| name | family | status | structure recall | symbol recall | corr | missing required structure |
| --- | --- | --- | ---: | ---: | ---: | --- |
| HSTRICTV3D_GSQRTSGLOB_0019 | sqrt_boundary_mix | shape_ok_structure_miss | 0.00 | 0.00 | 1.000 | sqrt |
| HSTRICTV3D_GSQRTSGLOB_0296 | sqrt_boundary_mix | shape_ok_structure_miss | 0.00 | 0.20 | 1.000 | fourier,sqrt |
| HSTRICTV3D_GBNDSEDGE_0165 | boundary_layer | shape_ok_structure_miss | 0.00 | 0.25 | 1.000 | boundary |
| HSTRICTV3D_GRATSGLOB_0126 | rational_mixture | shape_ok_structure_miss | 0.00 | 0.50 | 0.985 | rational |
| HSTRICTV3D_GRATSGLOB_0220 | rational_mixture | shape_ok_structure_miss | 0.00 | 0.50 | 0.989 | rational |
| HSTRICTV3D_GRATSMIX_0068 | rational_mixture | shape_ok_structure_miss | 0.00 | 0.50 | 0.995 | rational |
| HSTRICTV3D_GSQRTSGLOB_0061 | sqrt_boundary_mix | shape_ok_structure_miss | 0.00 | 0.50 | 0.998 | sqrt |
| HSTRICTV3D_GSQRTSGLOB_0166 | sqrt_boundary_mix | shape_ok_structure_miss | 0.00 | 0.50 | 1.000 | sqrt |
| HSTRICTV3D_GRATSLOC_0081 | rational_mixture | shape_ok_structure_miss | 0.00 | 0.50 | 1.000 | rational |
| HSTRICTV3D_GSQRTSGLOB_0046 | sqrt_boundary_mix | shape_ok_structure_miss | 0.00 | 0.50 | 1.000 | sqrt |
| HSTRICTV3D_GSQRTSGLOB_0208 | sqrt_boundary_mix | shape_ok_structure_miss | 0.00 | 0.50 | 1.000 | sqrt |
| HSTRICTV3D_GRATSMIX_0182 | rational_mixture | shape_ok_structure_miss | 0.00 | 0.50 | 1.000 | rational |
| HSTRICTV3D_GSQRTSGLOB_0002 | sqrt_boundary_mix | shape_ok_structure_miss | 0.00 | 0.50 | 1.000 | sqrt |
| HSTRICTV3D_GSQRTSGLOB_0170 | sqrt_boundary_mix | shape_ok_structure_miss | 0.00 | 0.50 | 1.000 | sqrt |
| HSTRICTV3D_GSTEPSLOC_0247 | smooth_step_combo | shape_ok_structure_miss | 0.00 | 0.67 | 1.000 | step |
| HSTRICTV3D_GBNDSEDGE_0129 | boundary_layer | shape_ok_structure_miss | 0.00 | 0.75 | 1.000 | boundary |
| HSTRICTV3D_GMSCLSMIX_0083 | multiscale_hybrid | shape_ok_structure_miss | 0.33 | 0.33 | 0.980 | fourier,multiscale |
| HSTRICTV3D_GMSCLSLOC_0169 | multiscale_hybrid | shape_ok_structure_miss | 0.33 | 0.67 | 0.958 | multiscale,rational |
| HSTRICTV3D_GMSCLSGLOB_0117 | multiscale_hybrid | shape_ok_structure_miss | 0.33 | 0.67 | 0.998 | multiscale,rational |
| HSTRICTV3D_GMSCLSMIX_0112 | multiscale_hybrid | shape_ok_structure_miss | 0.33 | 0.71 | 0.921 | multiscale,rational |

## Row-level files

- `heat_symbol_structure_rows.csv`: all 300 rows with true symbols, proposal symbols, matched/missing structure, true formula, and proposal formula.
- `heat_symbol_structure_rows.json`: same content as JSON.
