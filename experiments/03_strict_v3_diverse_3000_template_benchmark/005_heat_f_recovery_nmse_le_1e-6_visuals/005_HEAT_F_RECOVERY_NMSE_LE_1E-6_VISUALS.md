# Heat f 복원: NMSE <= 1e-6 케이스 전체 그래프

이 보고서는 `experiments/03_strict_v3_diverse_3000_template_benchmark/002_heat_symbol_structure_diagnostic/heat_symbol_structure_rows.json`에서 `dictionary_nmse_vs_true <= 1.0000e-06`인 케이스만 전부 모아 그린 것입니다.

- 선택된 케이스: 30 / 300
- 데이터 위치: `data/benchmarks/strict_v3_diverse_300x2/heat`
- 그림: 파란 실선은 정답 `f(x)`, 주황 점선은 dictionary proposal의 `f(x)`입니다.
- 아래 오차 그래프는 `proposal - true`입니다.
- 주의: 원본 `heat_symbol_structure_rows.json`의 `proposal_expr` 문자열에는 least-squares 절편(intercept)이 빠져 있습니다. 이 보고서는 dictionary fit을 재실행해서 절편까지 포함한 실제 예측값을 그렸습니다.
- 수식 안의 숫자는 표시용으로 소수 둘째 자리까지 반올림했고, 수치 지표는 scientific notation으로 적었습니다.

## 지표 뜻

- `NMSE`: `sum((f_pred - f_true)^2) / sum(f_true^2)`입니다. raw MSE가 아니라 정규화된 오차입니다.
- `sqrt(NMSE)`: 정규화 RMSE처럼 읽으면 됩니다. 예를 들어 NMSE가 `1.0000e-06`이면 RMS 오차가 정답 RMS의 약 `1.0000e-03` 수준입니다.
- `corr`: 정답 `f(x)`와 제안 `f(x)`의 상관계수입니다. 모양이 비슷하면 높지만, 수식 심볼/파라미터가 맞았다는 뜻은 아닙니다.
- `structure recall`, `symbol recall`: 수식 구조/심볼이 얼마나 포함됐는지 보는 진단값입니다. 숫자 그래프가 좋아도 이 값이 낮으면 수식 복원은 실패한 것입니다.

중요: 이 30개는 숫자 NMSE 기준으로 제일 좋은 축에 속하는 케이스만 모은 것입니다. 이 목록에 들어왔다고 해서 수식 자체를 정확히 찾았다는 뜻은 아닙니다.

## 요약

- status counts: `{'strong_symbolic_structure': 18, 'partial_structure': 8, 'shape_ok_structure_miss': 4}`
- family counts: `{'boundary_layer': 8, 'nested_trig_modulation': 4, 'poly_centered': 3, 'gaussian_mixture': 4, 'smooth_step_combo': 3, 'product_poly_fourier': 2, 'sqrt_boundary_mix': 3, 'rational_mixture': 1, 'localized_wave_packet': 2}`

| # | 케이스 | family | status | NMSE | sqrt(NMSE) | corr | structure recall | symbol recall | 그림 |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | HSTRICTV3D_GBNDSEDGE_0226 | boundary_layer | strong_symbolic_structure | 6.0417e-18 | 2.4580e-09 | 1.0000000e+00 | 1.000e+00 | 1.000e+00 | [png](images/01_HSTRICTV3D_GBNDSEDGE_0226_true_vs_proposal.png) |
| 2 | HSTRICTV3D_GCOMPSGLOB_0235 | nested_trig_modulation | partial_structure | 2.3103e-14 | 1.5200e-07 | 1.0000000e+00 | 6.667e-01 | 8.333e-01 | [png](images/02_HSTRICTV3D_GCOMPSGLOB_0235_true_vs_proposal.png) |
| 3 | HSTRICTV3D_GBNDSEDGE_0110 | boundary_layer | strong_symbolic_structure | 6.6875e-13 | 8.1777e-07 | 1.0000000e+00 | 1.000e+00 | 1.000e+00 | [png](images/03_HSTRICTV3D_GBNDSEDGE_0110_true_vs_proposal.png) |
| 4 | HSTRICTV3D_GBNDSEDGE_0140 | boundary_layer | strong_symbolic_structure | 1.9816e-12 | 1.4077e-06 | 1.0000000e+00 | 1.000e+00 | 1.000e+00 | [png](images/04_HSTRICTV3D_GBNDSEDGE_0140_true_vs_proposal.png) |
| 5 | HSTRICTV3D_GCOMPSMIX_0132 | nested_trig_modulation | partial_structure | 3.5385e-11 | 5.9485e-06 | 1.0000000e+00 | 6.667e-01 | 8.333e-01 | [png](images/05_HSTRICTV3D_GCOMPSMIX_0132_true_vs_proposal.png) |
| 6 | HSTRICTV3D_GCOMPSGLOB_0008 | nested_trig_modulation | partial_structure | 2.6281e-10 | 1.6211e-05 | 1.0000000e+00 | 5.000e-01 | 8.000e-01 | [png](images/06_HSTRICTV3D_GCOMPSGLOB_0008_true_vs_proposal.png) |
| 7 | HSTRICTV3D_GPOLYSGLOB_0254 | poly_centered | strong_symbolic_structure | 4.7002e-10 | 2.1680e-05 | 1.0000000e+00 | 1.000e+00 | 1.000e+00 | [png](images/07_HSTRICTV3D_GPOLYSGLOB_0254_true_vs_proposal.png) |
| 8 | HSTRICTV3D_GGAUSSLOC_0250 | gaussian_mixture | strong_symbolic_structure | 1.0786e-09 | 3.2842e-05 | 1.0000000e+00 | 1.000e+00 | 1.000e+00 | [png](images/08_HSTRICTV3D_GGAUSSLOC_0250_true_vs_proposal.png) |
| 9 | HSTRICTV3D_GGAUSSMIX_0034 | gaussian_mixture | strong_symbolic_structure | 1.8284e-09 | 4.2760e-05 | 1.0000000e+00 | 1.000e+00 | 1.000e+00 | [png](images/09_HSTRICTV3D_GGAUSSMIX_0034_true_vs_proposal.png) |
| 10 | HSTRICTV3D_GPOLYSGLOB_0093 | poly_centered | strong_symbolic_structure | 2.4289e-09 | 4.9284e-05 | 9.9999999e-01 | 1.000e+00 | 1.000e+00 | [png](images/10_HSTRICTV3D_GPOLYSGLOB_0093_true_vs_proposal.png) |
| 11 | HSTRICTV3D_GBNDSEDGE_0284 | boundary_layer | strong_symbolic_structure | 2.4886e-09 | 4.9886e-05 | 1.0000000e+00 | 1.000e+00 | 1.000e+00 | [png](images/11_HSTRICTV3D_GBNDSEDGE_0284_true_vs_proposal.png) |
| 12 | HSTRICTV3D_GSTEPSMIX_0146 | smooth_step_combo | strong_symbolic_structure | 3.6986e-09 | 6.0816e-05 | 1.0000000e+00 | 1.000e+00 | 1.000e+00 | [png](images/12_HSTRICTV3D_GSTEPSMIX_0146_true_vs_proposal.png) |
| 13 | HSTRICTV3D_GPOLYSGLOB_0186 | poly_centered | strong_symbolic_structure | 7.3755e-09 | 8.5881e-05 | 9.9999899e-01 | 1.000e+00 | 1.000e+00 | [png](images/13_HSTRICTV3D_GPOLYSGLOB_0186_true_vs_proposal.png) |
| 14 | HSTRICTV3D_GPRODSMIX_0063 | product_poly_fourier | strong_symbolic_structure | 7.4928e-09 | 8.6561e-05 | 9.9999999e-01 | 1.000e+00 | 1.000e+00 | [png](images/14_HSTRICTV3D_GPRODSMIX_0063_true_vs_proposal.png) |
| 15 | HSTRICTV3D_GSQRTSGLOB_0170 | sqrt_boundary_mix | shape_ok_structure_miss | 8.4508e-09 | 9.1928e-05 | 9.9999994e-01 | 0.000e+00 | 5.000e-01 | [png](images/15_HSTRICTV3D_GSQRTSGLOB_0170_true_vs_proposal.png) |
| 16 | HSTRICTV3D_GBNDSEDGE_0129 | boundary_layer | shape_ok_structure_miss | 9.1357e-09 | 9.5581e-05 | 9.9999999e-01 | 0.000e+00 | 7.500e-01 | [png](images/16_HSTRICTV3D_GBNDSEDGE_0129_true_vs_proposal.png) |
| 17 | HSTRICTV3D_GBNDSEDGE_0165 | boundary_layer | shape_ok_structure_miss | 9.1480e-09 | 9.5645e-05 | 1.0000000e+00 | 0.000e+00 | 2.500e-01 | [png](images/17_HSTRICTV3D_GBNDSEDGE_0165_true_vs_proposal.png) |
| 18 | HSTRICTV3D_GPRODSMIX_0197 | product_poly_fourier | partial_structure | 2.1447e-08 | 1.4645e-04 | 9.9999998e-01 | 7.500e-01 | 8.000e-01 | [png](images/18_HSTRICTV3D_GPRODSMIX_0197_true_vs_proposal.png) |
| 19 | HSTRICTV3D_GGAUSSGLOB_0070 | gaussian_mixture | strong_symbolic_structure | 4.5326e-08 | 2.1290e-04 | 9.9999992e-01 | 1.000e+00 | 1.000e+00 | [png](images/19_HSTRICTV3D_GGAUSSGLOB_0070_true_vs_proposal.png) |
| 20 | HSTRICTV3D_GBNDSMIX_0255 | boundary_layer | partial_structure | 1.1797e-07 | 3.4347e-04 | 9.9999991e-01 | 5.000e-01 | 8.750e-01 | [png](images/20_HSTRICTV3D_GBNDSMIX_0255_true_vs_proposal.png) |
| 21 | HSTRICTV3D_GSTEPSGLOB_0143 | smooth_step_combo | strong_symbolic_structure | 1.2400e-07 | 3.5213e-04 | 9.9999975e-01 | 1.000e+00 | 1.000e+00 | [png](images/21_HSTRICTV3D_GSTEPSGLOB_0143_true_vs_proposal.png) |
| 22 | HSTRICTV3D_GBNDSEDGE_0188 | boundary_layer | partial_structure | 2.2784e-07 | 4.7733e-04 | 9.9999986e-01 | 5.000e-01 | 8.750e-01 | [png](images/22_HSTRICTV3D_GBNDSEDGE_0188_true_vs_proposal.png) |
| 23 | HSTRICTV3D_GCOMPSMIX_0152 | nested_trig_modulation | partial_structure | 3.0721e-07 | 5.5426e-04 | 9.9999984e-01 | 6.667e-01 | 8.000e-01 | [png](images/23_HSTRICTV3D_GCOMPSMIX_0152_true_vs_proposal.png) |
| 24 | HSTRICTV3D_GRATSGLOB_0021 | rational_mixture | strong_symbolic_structure | 3.1910e-07 | 5.6489e-04 | 9.9999918e-01 | 1.000e+00 | 1.000e+00 | [png](images/24_HSTRICTV3D_GRATSGLOB_0021_true_vs_proposal.png) |
| 25 | HSTRICTV3D_GENVFSLOC_0173 | localized_wave_packet | strong_symbolic_structure | 3.9963e-07 | 6.3216e-04 | 9.9999978e-01 | 1.000e+00 | 1.000e+00 | [png](images/25_HSTRICTV3D_GENVFSLOC_0173_true_vs_proposal.png) |
| 26 | HSTRICTV3D_GSQRTSGLOB_0019 | sqrt_boundary_mix | shape_ok_structure_miss | 4.5935e-07 | 6.7776e-04 | 9.9999784e-01 | 0.000e+00 | 0.000e+00 | [png](images/26_HSTRICTV3D_GSQRTSGLOB_0019_true_vs_proposal.png) |
| 27 | HSTRICTV3D_GENVFSLOC_0265 | localized_wave_packet | strong_symbolic_structure | 4.6589e-07 | 6.8256e-04 | 9.9999973e-01 | 1.000e+00 | 1.000e+00 | [png](images/27_HSTRICTV3D_GENVFSLOC_0265_true_vs_proposal.png) |
| 28 | HSTRICTV3D_GGAUSSLOC_0138 | gaussian_mixture | strong_symbolic_structure | 4.8144e-07 | 6.9386e-04 | 9.9999971e-01 | 1.000e+00 | 1.000e+00 | [png](images/28_HSTRICTV3D_GGAUSSLOC_0138_true_vs_proposal.png) |
| 29 | HSTRICTV3D_GSTEPSLOC_0125 | smooth_step_combo | strong_symbolic_structure | 6.7509e-07 | 8.2164e-04 | 9.9999958e-01 | 1.000e+00 | 1.000e+00 | [png](images/29_HSTRICTV3D_GSTEPSLOC_0125_true_vs_proposal.png) |
| 30 | HSTRICTV3D_GSQRTSGLOB_0031 | sqrt_boundary_mix | partial_structure | 7.7894e-07 | 8.8258e-04 | 9.9999828e-01 | 5.000e-01 | 8.000e-01 | [png](images/30_HSTRICTV3D_GSQRTSGLOB_0031_true_vs_proposal.png) |

## 케이스별 그래프

### 01. HSTRICTV3D_GBNDSEDGE_0226 — boundary_layer

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `6.041750e-18` / `2.457997e-09` / `1.00000000e+00`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GBNDSEDGE_0226](images/01_HSTRICTV3D_GBNDSEDGE_0226_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(14.52)*(-1.31*(exp(-(x/0.28)**2) + exp(-((1.00 - x)/0.28)**2)))
```

dictionary proposal f(x), 표시용 반올림:

```text
(10.75) + (-13.79)*(cos(2.00*pi*x0)) + (-2.27)*(1.00/(1.00+8.00*(x0-0.50)**2)) + (-15.01)*(sin(1.00*pi*x0)) + (-52.62)*((x0-0.50)**2) +
(-1.99)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) + (-9.40)*(exp(-((x0-0.50)/0.26)**2)) + (0.02)*(1.00/(1.00+20.00*(x0-0.50)**2)) +
(-0.00)*(1.00/(1.00+45.00*(x0-0.50)**2)) + (0.16)*(cos(2.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) +
(0.40)*(exp(-((x0-0.50)/0.18)**2)) + (-0.00)*(sin(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) +
(-0.04)*(cos(2.00*pi*x0)*exp(-((x0-0.50)/0.26)**2))
```

선택된 dictionary terms:

```text
cos(2.00*pi*x0) ; 1.00/(1.00+8.00*(x0-0.50)**2) ; sin(1.00*pi*x0) ; (x0-0.50)**2 ; exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2) ; exp(-((x0-0.50)/0.26)**2) ;
1.00/(1.00+20.00*(x0-0.50)**2) ; 1.00/(1.00+45.00*(x0-0.50)**2) ; cos(2.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; exp(-((x0-0.50)/0.18)**2) ;
sin(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ; cos(2.00*pi*x0)*exp(-((x0-0.50)/0.26)**2)
```

### 02. HSTRICTV3D_GCOMPSGLOB_0235 — nested_trig_modulation

- status: `partial_structure`
- NMSE / sqrt(NMSE) / corr: `2.310295e-14` / `1.519965e-07` / `1.00000000e+00`
- structure recall / symbol recall: `6.6667e-01` / `8.3333e-01`
- missing required structure: `nested_trig`
- missing symbols: `nested_trig`

![HSTRICTV3D_GCOMPSGLOB_0235](images/02_HSTRICTV3D_GCOMPSGLOB_0235_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(15.00)*((1.80*sin(3.00*pi*x + 0.67*cos(1.00*pi*x))) + -0.90*(x - 0.50)**2)
```

dictionary proposal f(x), 표시용 반올림:

```text
(272.85) + (1631.21)*(exp(-((x0-0.50)/0.26)**2)) + (13.36)*(1.00/(1.00+20.00*(x0-0.50)**2)) + (-103.38)*(exp(-((x0-0.50)/0.18)**2)) +
(153.01)*(cos(2.00*pi*x0)) + (-1428.49)*(1.00/(1.00+8.00*(x0-0.50)**2)) + (-0.56)*(1.00/(1.00+45.00*(x0-0.50)**2)) +
(45.21)*(cos(2.00*pi*x0)*exp(-((x0-0.50)/0.26)**2)) + (69.37)*(sin(3.00*pi*x0)) + (0.03)*(1.00/(1.00+90.00*(x0-0.50)**2)) +
(-29.34)*(cos(2.00*pi*x0)*exp(-((x0-0.50)/0.18)**2)) + (121.19)*(cos(2.00*pi*x0)*exp(-((x0-0.35)/0.26)**2)) +
(121.19)*(cos(2.00*pi*x0)*exp(-((x0-0.65)/0.26)**2))
```

선택된 dictionary terms:

```text
exp(-((x0-0.50)/0.26)**2) ; 1.00/(1.00+20.00*(x0-0.50)**2) ; exp(-((x0-0.50)/0.18)**2) ; cos(2.00*pi*x0) ; 1.00/(1.00+8.00*(x0-0.50)**2) ;
1.00/(1.00+45.00*(x0-0.50)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.50)/0.26)**2) ; sin(3.00*pi*x0) ; 1.00/(1.00+90.00*(x0-0.50)**2) ;
cos(2.00*pi*x0)*exp(-((x0-0.50)/0.18)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.35)/0.26)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.65)/0.26)**2)
```

### 03. HSTRICTV3D_GBNDSEDGE_0110 — boundary_layer

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `6.687549e-13` / `8.177743e-07` / `1.00000000e+00`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GBNDSEDGE_0110](images/03_HSTRICTV3D_GBNDSEDGE_0110_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(38.62)*(-1.57*(exp(-(x/0.19)**2) + exp(-((1.00 - x)/0.19)**2))*cos(2.00*pi*x))
```

dictionary proposal f(x), 표시용 반올림:

```text
(84.00) + (-48.61)*(cos(2.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) +
(-83.89)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) + (149.03)*(cos(2.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) +
(18.41)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) + (-440.78)*((x0-0.50)**2) + (-84.12)*(sin(1.00*pi*x0)) +
(27.25)*(sin(3.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(13.77)*(sin(5.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(-29.00)*(sin(5.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) + (-240.35)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) +
(-8.78)*(sin(7.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(171.13)*(cos(2.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)))
```

선택된 dictionary terms:

```text
cos(2.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2) ;
cos(2.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ; exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2) ; (x0-0.50)**2 ; sin(1.00*pi*x0) ;
sin(3.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ; sin(5.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ;
sin(5.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ; exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2) ;
sin(7.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ; cos(2.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))
```

### 04. HSTRICTV3D_GBNDSEDGE_0140 — boundary_layer

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `1.981648e-12` / `1.407710e-06` / `1.00000000e+00`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GBNDSEDGE_0140](images/04_HSTRICTV3D_GBNDSEDGE_0140_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(90.26)*(-1.16*(exp(-(x/0.07)**2) - exp(-((1.00 - x)/0.07)**2))*cos(6.00*pi*x))
```

dictionary proposal f(x), 표시용 반올림:

```text
(0.00) + (-597.66)*(cos(3.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2))) +
(40.21)*(cos(7.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(997.41)*(cos(5.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2))) +
(-77.26)*(cos(5.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(-542.20)*(cos(7.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2))) +
(15.93)*(cos(3.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(0.05)*(cos(5.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) +
(100.34)*(cos(9.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2))) +
(-41.69)*(cos(9.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(0.21)*(cos(7.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) +
(0.03)*(sin(2.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2))) +
(0.22)*(cos(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)))
```

선택된 dictionary terms:

```text
cos(3.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2)) ; cos(7.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ;
cos(5.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2)) ; cos(5.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ;
cos(7.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2)) ; cos(3.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ;
cos(5.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ; cos(9.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2)) ;
cos(9.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ; cos(7.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ;
sin(2.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2)) ; cos(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))
```

### 05. HSTRICTV3D_GCOMPSMIX_0132 — nested_trig_modulation

- status: `partial_structure`
- NMSE / sqrt(NMSE) / corr: `3.538514e-11` / `5.948541e-06` / `1.00000000e+00`
- structure recall / symbol recall: `6.6667e-01` / `8.3333e-01`
- missing required structure: `nested_trig`
- missing symbols: `nested_trig`

![HSTRICTV3D_GCOMPSMIX_0132](images/05_HSTRICTV3D_GCOMPSMIX_0132_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(40.10)*((1.15*cos(6.00*pi*x + 0.18*sin(2.00*pi*x))) + 0.81*(x - 0.50)**2)
```

dictionary proposal f(x), 표시용 반올림:

```text
(8.16) + (46.01)*(cos(6.00*pi*x0)) + (956.15)*(sin(5.00*pi*x0)*exp(-((x0-0.50)/0.26)**2)) +
(-563.51)*(sin(5.00*pi*x0)*exp(-((x0-0.50)/0.18)**2)) + (-187.12)*(sin(5.00*pi*x0)*exp(-((x0-0.35)/0.26)**2)) +
(-187.12)*(sin(5.00*pi*x0)*exp(-((x0-0.65)/0.26)**2)) + (-0.00)*(sin(5.00*pi*x0*x0)) + (-1.33)*(sin(7.00*pi*x0)*exp(-((x0-0.50)/0.26)**2)) +
(6.08)*(sin(5.00*pi*x0)) + (2.35)*(sin(7.00*pi*x0)) + (-30.71)*(sin(7.00*pi*x0)*exp(-((x0-0.50)/0.18)**2)) +
(-168.54)*(sin(5.00*pi*x0)*exp(-((x0-0.35)/0.18)**2)) + (-168.54)*(sin(5.00*pi*x0)*exp(-((x0-0.65)/0.18)**2))
```

선택된 dictionary terms:

```text
cos(6.00*pi*x0) ; sin(5.00*pi*x0)*exp(-((x0-0.50)/0.26)**2) ; sin(5.00*pi*x0)*exp(-((x0-0.50)/0.18)**2) ; sin(5.00*pi*x0)*exp(-((x0-0.35)/0.26)**2) ;
sin(5.00*pi*x0)*exp(-((x0-0.65)/0.26)**2) ; sin(5.00*pi*x0*x0) ; sin(7.00*pi*x0)*exp(-((x0-0.50)/0.26)**2) ; sin(5.00*pi*x0) ; sin(7.00*pi*x0) ;
sin(7.00*pi*x0)*exp(-((x0-0.50)/0.18)**2) ; sin(5.00*pi*x0)*exp(-((x0-0.35)/0.18)**2) ; sin(5.00*pi*x0)*exp(-((x0-0.65)/0.18)**2)
```

### 06. HSTRICTV3D_GCOMPSGLOB_0008 — nested_trig_modulation

- status: `partial_structure`
- NMSE / sqrt(NMSE) / corr: `2.628055e-10` / `1.621128e-05` / `1.00000000e+00`
- structure recall / symbol recall: `5.0000e-01` / `8.0000e-01`
- missing required structure: `nested_trig`
- missing symbols: `nested_trig`

![HSTRICTV3D_GCOMPSGLOB_0008](images/06_HSTRICTV3D_GCOMPSGLOB_0008_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(7.82)*(1.48*sin(5.00*pi*x + 0.79*cos(1.00*pi*x)))
```

dictionary proposal f(x), 표시용 반올림:

```text
(0.33) + (7.90)*(cos(4.00*pi*x0)) + (22.77)*(sin(5.00*pi*x0)) + (21.75)*(sin(5.00*pi*x0)*exp(-((x0-0.50)/0.26)**2)) +
(-38.09)*(sin(5.00*pi*x0)*exp(-((x0-0.65)/0.26)**2)) + (-38.09)*(sin(5.00*pi*x0)*exp(-((x0-0.35)/0.26)**2)) +
(2.46)*(sin(7.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) + (9.46)*(sin(5.00*pi*x0)*exp(-((x0-0.75)/0.26)**2)) +
(9.46)*(sin(5.00*pi*x0)*exp(-((x0-0.25)/0.26)**2)) + (-16.12)*(sin(5.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) +
(1.66)*(sin(5.00*pi*x0)*exp(-((x0-0.50)/0.18)**2)) + (4.37)*(sin(5.00*pi*x0)*exp(-((x0-0.65)/0.18)**2)) +
(4.37)*(sin(5.00*pi*x0)*exp(-((x0-0.35)/0.18)**2))
```

선택된 dictionary terms:

```text
cos(4.00*pi*x0) ; sin(5.00*pi*x0) ; sin(5.00*pi*x0)*exp(-((x0-0.50)/0.26)**2) ; sin(5.00*pi*x0)*exp(-((x0-0.65)/0.26)**2) ;
sin(5.00*pi*x0)*exp(-((x0-0.35)/0.26)**2) ; sin(7.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; sin(5.00*pi*x0)*exp(-((x0-0.75)/0.26)**2) ;
sin(5.00*pi*x0)*exp(-((x0-0.25)/0.26)**2) ; sin(5.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; sin(5.00*pi*x0)*exp(-((x0-0.50)/0.18)**2) ;
sin(5.00*pi*x0)*exp(-((x0-0.65)/0.18)**2) ; sin(5.00*pi*x0)*exp(-((x0-0.35)/0.18)**2)
```

### 07. HSTRICTV3D_GPOLYSGLOB_0254 — poly_centered

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `4.700186e-10` / `2.167991e-05` / `9.99999998e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GPOLYSGLOB_0254](images/07_HSTRICTV3D_GPOLYSGLOB_0254_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(60.80)*((1.00 - x)*(-0.45*1.00 - 0.78*(x - 0.50) + 0.57*(x - 0.50)**3 + 0.68*(x - 0.50)**4 + 0.67*(x - 0.50)**5))
```

dictionary proposal f(x), 표시용 반올림:

```text
(7.33) + (-0.64)*(cos(2.00*pi*x0)*exp(-((x0-0.92)/0.26)**2)) + (-16.06)*(sin(1.00*pi*x0)) + (-29.79)*((x0-0.50)**2) +
(0.82)*(tanh(6.00*(x0-0.92))) + (-0.14)*(cos(2.00*pi*x0)*exp(-((x0-0.85)/0.26)**2)) + (0.07)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))
+ (0.03)*(tanh(12.00*(x0-0.85))) + (3.93)*(tanh(6.00*(x0-0.85))) + (-0.87)*(cos(2.00*pi*x0)*exp(-((x0-0.92)/0.18)**2)) +
(-1.23)*(cos(2.00*pi*x0)) + (-1.05)*(1.00/(1.00+8.00*(x0-0.50)**2)) + (-0.78)*(1.00/(1.00+8.00*(x0-0.35)**2))
```

선택된 dictionary terms:

```text
cos(2.00*pi*x0)*exp(-((x0-0.92)/0.26)**2) ; sin(1.00*pi*x0) ; (x0-0.50)**2 ; tanh(6.00*(x0-0.92)) ; cos(2.00*pi*x0)*exp(-((x0-0.85)/0.26)**2) ;
exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2) ; tanh(12.00*(x0-0.85)) ; tanh(6.00*(x0-0.85)) ; cos(2.00*pi*x0)*exp(-((x0-0.92)/0.18)**2) ; cos(2.00*pi*x0) ;
1.00/(1.00+8.00*(x0-0.50)**2) ; 1.00/(1.00+8.00*(x0-0.35)**2)
```

### 08. HSTRICTV3D_GGAUSSLOC_0250 — gaussian_mixture

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `1.078603e-09` / `3.284209e-05` / `9.99999999e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GGAUSSLOC_0250](images/08_HSTRICTV3D_GGAUSSLOC_0250_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(47.33)*(-1.24*exp(-((x - 0.90)/0.12)**2))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-1.27) + (0.33)*(exp(-((x0-0.92)/0.18)**2)) + (-42.31)*(exp(-((x0-0.92)/0.12)**2)) + (-0.73)*(1.00/(1.00+90.00*(x0-0.92)**2)) +
(4.94)*(cos(2.00*pi*x0)*exp(-((x0-0.85)/0.12)**2)) + (0.28)*(1.00/(1.00+45.00*(x0-0.92)**2)) + (-1.39)*(tanh(12.00*(x0-0.75))) +
(0.14)*(tanh(24.00*(x0-0.75))) + (0.33)*(1.00/(1.00+180.00*(x0-0.92)**2)) + (32.14)*(sin(3.00*pi*x0)*exp(-((x0-0.92)/0.12)**2)) +
(-0.02)*(tanh(48.00*(x0-0.75))) + (-0.29)*(cos(2.00*pi*x0)*exp(-((x0-0.85)/0.18)**2)) + (75.99)*(sin(2.00*pi*x0)*exp(-((x0-0.92)/0.12)**2))
```

선택된 dictionary terms:

```text
exp(-((x0-0.92)/0.18)**2) ; exp(-((x0-0.92)/0.12)**2) ; 1.00/(1.00+90.00*(x0-0.92)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.85)/0.12)**2) ;
1.00/(1.00+45.00*(x0-0.92)**2) ; tanh(12.00*(x0-0.75)) ; tanh(24.00*(x0-0.75)) ; 1.00/(1.00+180.00*(x0-0.92)**2) ; sin(3.00*pi*x0)*exp(-((x0-0.92)/0.12)**2) ;
tanh(48.00*(x0-0.75)) ; cos(2.00*pi*x0)*exp(-((x0-0.85)/0.18)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.92)/0.12)**2)
```

### 09. HSTRICTV3D_GGAUSSMIX_0034 — gaussian_mixture

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `1.828407e-09` / `4.275988e-05` / `9.99999998e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GGAUSSMIX_0034](images/09_HSTRICTV3D_GGAUSSMIX_0034_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(2.11)*(-2.04*exp(-((x - 0.15)/0.27)**2))
```

dictionary proposal f(x), 표시용 반올림:

```text
(0.43) + (-6.56)*(exp(-((x0-0.15)/0.26)**2)) + (0.12)*(1.00/(1.00+20.00*(x0-0.15)**2)) + (-0.39)*(tanh(6.00*(x0-0.35))) +
(-7.26)*(1.00/(1.00+8.00*(x0-0.08)**2)) + (0.04)*(tanh(12.00*(x0-0.35))) + (5.33)*(1.00/(1.00+8.00*(x0-0.15)**2)) +
(-0.01)*(1.00/(1.00+45.00*(x0-0.15)**2)) + (-0.11)*(exp(-((x0-0.15)/0.18)**2)) + (2.88)*(exp(-((x0-0.08)/0.26)**2)) +
(-0.00)*(tanh(24.00*(x0-0.35))) + (0.51)*(1.00/(1.00+20.00*(x0-0.08)**2)) + (0.06)*(1.00/(1.00+8.00*(x0-0.75)**2))
```

선택된 dictionary terms:

```text
exp(-((x0-0.15)/0.26)**2) ; 1.00/(1.00+20.00*(x0-0.15)**2) ; tanh(6.00*(x0-0.35)) ; 1.00/(1.00+8.00*(x0-0.08)**2) ; tanh(12.00*(x0-0.35)) ;
1.00/(1.00+8.00*(x0-0.15)**2) ; 1.00/(1.00+45.00*(x0-0.15)**2) ; exp(-((x0-0.15)/0.18)**2) ; exp(-((x0-0.08)/0.26)**2) ; tanh(24.00*(x0-0.35)) ;
1.00/(1.00+20.00*(x0-0.08)**2) ; 1.00/(1.00+8.00*(x0-0.75)**2)
```

### 10. HSTRICTV3D_GPOLYSGLOB_0093 — poly_centered

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `2.428943e-09` / `4.928431e-05` / `9.99999994e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GPOLYSGLOB_0093](images/10_HSTRICTV3D_GPOLYSGLOB_0093_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(31.30)*((1.00 - x)*(-0.62*1.00 + 0.94*(x - 0.50)**2))
```

dictionary proposal f(x), 표시용 반올림:

```text
(28.88) + (-116.96)*(1.00/(1.00+8.00*(x0-0.92)**2)) + (14.09)*(x0**2) + (-1.04)*(tanh(6.00*(x0-0.65))) + (-18.86)*(cos(1.00*pi*x0*x0)) +
(11.97)*(1.00/(1.00+20.00*(x0-0.92)**2)) + (-0.16)*(1.00/(1.00+8.00*(x0-0.25)**2)) + (-13.78)*(cos(1.00*pi*x0)) + (-12.74)*(x0**3) +
(32.84)*(1.00/(1.00+8.00*(x0-0.85)**2)) + (-1.29)*(exp(-((x0-0.85)/0.26)**2)) + (11.06)*(exp(-((x0-0.92)/0.26)**2)) +
(2.68)*(1.00/(1.00+20.00*(x0-0.85)**2))
```

선택된 dictionary terms:

```text
1.00/(1.00+8.00*(x0-0.92)**2) ; x0**2 ; tanh(6.00*(x0-0.65)) ; cos(1.00*pi*x0*x0) ; 1.00/(1.00+20.00*(x0-0.92)**2) ; 1.00/(1.00+8.00*(x0-0.25)**2) ;
cos(1.00*pi*x0) ; x0**3 ; 1.00/(1.00+8.00*(x0-0.85)**2) ; exp(-((x0-0.85)/0.26)**2) ; exp(-((x0-0.92)/0.26)**2) ; 1.00/(1.00+20.00*(x0-0.85)**2)
```

### 11. HSTRICTV3D_GBNDSEDGE_0284 — boundary_layer

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `2.488567e-09` / `4.988554e-05` / `9.99999999e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GBNDSEDGE_0284](images/11_HSTRICTV3D_GBNDSEDGE_0284_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(26.29)*(-2.02*(exp(-(x/0.09)**2) - exp(-((1.00 - x)/0.09)**2)))
```

dictionary proposal f(x), 표시용 반올림:

```text
(0.00) + (-9.99)*(cos(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) +
(-139.46)*(cos(3.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(-1.26)*(cos(3.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) +
(13.78)*(sin(2.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2))) +
(139.90)*(cos(5.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(0.96)*(cos(5.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) + (18.16)*((x0-0.50)**3) +
(-17.77)*(sin(2.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(171.00)*(cos(3.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2))) +
(-244.40)*(cos(5.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2))) +
(-54.17)*(cos(7.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) +
(86.55)*(cos(7.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2)))
```

선택된 dictionary terms:

```text
cos(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ; cos(3.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ;
cos(3.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; sin(2.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2)) ;
cos(5.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ; cos(5.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ; (x0-0.50)**3 ;
sin(2.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ; cos(3.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2)) ;
cos(5.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2)) ; cos(7.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ;
cos(7.00*pi*x0)*(exp(-(x0/0.04)**2)+exp(-((1.00-x0)/0.04)**2))
```

### 12. HSTRICTV3D_GSTEPSMIX_0146 — smooth_step_combo

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `3.698562e-09` / `6.081580e-05` / `9.99999997e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GSTEPSMIX_0146](images/12_HSTRICTV3D_GSTEPSMIX_0146_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(3.18)*(2.21*(1.00/(1.00 + exp(-10.30*(x - 0.73)))))
```

dictionary proposal f(x), 표시용 반올림:

```text
(3.97) + (-0.66)*(cos(1.00*pi*x0*x0)) + (-0.80)*(exp(-((x0-0.92)/0.26)**2)) + (2.57)*(tanh(6.00*(x0-0.75))) +
(0.22)*(1.00/(1.00+20.00*(x0-0.92)**2)) + (-0.67)*(x0**3) + (0.81)*(tanh(6.00*(x0-0.65))) + (0.04)*(1.00/(1.00+45.00*(x0-0.92)**2)) +
(0.16)*(x0**2) + (-0.02)*(tanh(12.00*(x0-0.65))) + (-0.04)*(tanh(12.00*(x0-0.75))) + (0.14)*(x0**4) + (-0.22)*(exp(-((x0-0.92)/0.18)**2))
```

선택된 dictionary terms:

```text
cos(1.00*pi*x0*x0) ; exp(-((x0-0.92)/0.26)**2) ; tanh(6.00*(x0-0.75)) ; 1.00/(1.00+20.00*(x0-0.92)**2) ; x0**3 ; tanh(6.00*(x0-0.65)) ;
1.00/(1.00+45.00*(x0-0.92)**2) ; x0**2 ; tanh(12.00*(x0-0.65)) ; tanh(12.00*(x0-0.75)) ; x0**4 ; exp(-((x0-0.92)/0.18)**2)
```

### 13. HSTRICTV3D_GPOLYSGLOB_0186 — poly_centered

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `7.375506e-09` / `8.588076e-05` / `9.99998988e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GPOLYSGLOB_0186](images/13_HSTRICTV3D_GPOLYSGLOB_0186_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(8.34)*(0.65*1.00 + 0.89*(x - 0.50)**3 - 0.49*(x - 0.50)**6 - 0.82*(x - 0.50)**7)
```

dictionary proposal f(x), 표시용 반올림:

```text
(3.13) + (-1.51)*((x0-0.50)**3) + (3.94)*(x0) + (2.37)*(x0-0.50) + (0.03)*(cos(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) +
(-0.01)*(cos(3.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) +
(0.01)*(sin(2.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) +
(-0.02)*(sin(2.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) + (1.76)*(x0**2) + (2.17)*(cos(1.00*pi*x0)) +
(0.07)*(1.00/(1.00+8.00*(x0-0.08)**2)) + (0.11)*(1.00/(1.00+20.00*(x0-0.08)**2)) + (-1.43)*(x0**3)
```

선택된 dictionary terms:

```text
(x0-0.50)**3 ; x0 ; x0-0.50 ; cos(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ; cos(3.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ;
sin(2.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ; sin(2.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ; x0**2 ; cos(1.00*pi*x0) ;
1.00/(1.00+8.00*(x0-0.08)**2) ; 1.00/(1.00+20.00*(x0-0.08)**2) ; x0**3
```

### 14. HSTRICTV3D_GPRODSMIX_0063 — product_poly_fourier

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `7.492773e-09` / `8.656080e-05` / `9.99999992e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GPRODSMIX_0063](images/14_HSTRICTV3D_GPRODSMIX_0063_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(31834.78)*((x*(1.00 - x))*(-0.67*(x - 0.50)**5)*(-1.81*cos(1.00*pi*x) + 1.21*cos(3.00*pi*x) + 0.31*sin(2.00*pi*x)))
```

dictionary proposal f(x), 표시용 반올림:

```text
(7578.82) + (-202.60)*(sin(3.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) + (1922.81)*(sin(3.00*pi*x0)) +
(13636.35)*(exp(-((x0-0.50)/0.26)**2)) + (-217.33)*(cos(2.00*pi*x0)) + (62.53)*(1.00/(1.00+20.00*(x0-0.50)**2)) +
(-22520.02)*(1.00/(1.00+8.00*(x0-0.50)**2)) + (4542.62)*(exp(-((x0-0.50)/0.18)**2)) + (4300.96)*(cos(2.00*pi*x0)*exp(-((x0-0.50)/0.26)**2))
+ (-1886.08)*(cos(2.00*pi*x0)*exp(-((x0-0.35)/0.26)**2)) + (-1886.08)*(cos(2.00*pi*x0)*exp(-((x0-0.65)/0.26)**2)) +
(1.16)*(1.00/(1.00+45.00*(x0-0.50)**2)) + (0.00)*(sin(2.00*pi*x0*x0))
```

선택된 dictionary terms:

```text
sin(3.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; sin(3.00*pi*x0) ; exp(-((x0-0.50)/0.26)**2) ; cos(2.00*pi*x0) ; 1.00/(1.00+20.00*(x0-0.50)**2)
; 1.00/(1.00+8.00*(x0-0.50)**2) ; exp(-((x0-0.50)/0.18)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.50)/0.26)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.35)/0.26)**2) ;
cos(2.00*pi*x0)*exp(-((x0-0.65)/0.26)**2) ; 1.00/(1.00+45.00*(x0-0.50)**2) ; sin(2.00*pi*x0*x0)
```

### 15. HSTRICTV3D_GSQRTSGLOB_0170 — sqrt_boundary_mix

- status: `shape_ok_structure_miss`
- NMSE / sqrt(NMSE) / corr: `8.450791e-09` / `9.192818e-05` / `9.99999936e-01`
- structure recall / symbol recall: `0.0000e+00` / `5.0000e-01`
- missing required structure: `sqrt`
- missing symbols: `sqrt`

![HSTRICTV3D_GSQRTSGLOB_0170](images/15_HSTRICTV3D_GSQRTSGLOB_0170_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(161.12)*(0.51*sqrt(x + 0.00)*sqrt(1.00 - x + 0.00))
```

dictionary proposal f(x), 표시용 반올림:

```text
(32759.77) + (-132095.96)*((x0-0.50)**2) + (-45432.08)*(sin(1.00*pi*x0)) + (7316.00)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) +
(-2660.19)*(cos(2.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) + (849.30)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) +
(-482.88)*(cos(2.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) + (20275.26)*(1.00/(1.00+8.00*(x0-0.50)**2)) +
(-11033.56)*(cos(2.00*pi*x0)) + (113.23)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) +
(-94.99)*(cos(2.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2))) + (-18384.48)*(exp(-((x0-0.50)/0.26)**2)) +
(-249.15)*(1.00/(1.00+20.00*(x0-0.50)**2))
```

선택된 dictionary terms:

```text
(x0-0.50)**2 ; sin(1.00*pi*x0) ; exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2) ; cos(2.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ;
exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2) ; cos(2.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ; 1.00/(1.00+8.00*(x0-0.50)**2) ; cos(2.00*pi*x0)
; exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2) ; cos(2.00*pi*x0)*(exp(-(x0/0.07)**2)+exp(-((1.00-x0)/0.07)**2)) ; exp(-((x0-0.50)/0.26)**2) ;
1.00/(1.00+20.00*(x0-0.50)**2)
```

### 16. HSTRICTV3D_GBNDSEDGE_0129 — boundary_layer

- status: `shape_ok_structure_miss`
- NMSE / sqrt(NMSE) / corr: `9.135734e-09` / `9.558103e-05` / `9.99999994e-01`
- structure recall / symbol recall: `0.0000e+00` / `7.5000e-01`
- missing required structure: `boundary`
- missing symbols: `boundary`

![HSTRICTV3D_GBNDSEDGE_0129](images/16_HSTRICTV3D_GBNDSEDGE_0129_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(52.34)*(-0.98*exp(-((1.00 - x)/0.23)**2))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-33.28) + (42.74)*(tanh(6.00*(x0-0.85))) + (14.78)*(x0**4) + (-19.29)*(exp(-((x0-0.92)/0.18)**2)) + (-60.94)*(tanh(6.00*(x0-0.92))) +
(2.68)*(1.00/(1.00+90.00*(x0-0.92)**2)) + (0.64)*(1.00/(1.00+45.00*(x0-0.92)**2)) + (-0.58)*(tanh(12.00*(x0-0.75))) +
(-15.75)*(tanh(6.00*(x0-0.75))) + (1.30)*(tanh(12.00*(x0-0.85))) + (-9.44)*(exp(-((x0-0.92)/0.12)**2)) + (-3.15)*(x0**3) +
(-0.07)*(1.00/(1.00+180.00*(x0-0.92)**2))
```

선택된 dictionary terms:

```text
tanh(6.00*(x0-0.85)) ; x0**4 ; exp(-((x0-0.92)/0.18)**2) ; tanh(6.00*(x0-0.92)) ; 1.00/(1.00+90.00*(x0-0.92)**2) ; 1.00/(1.00+45.00*(x0-0.92)**2) ;
tanh(12.00*(x0-0.75)) ; tanh(6.00*(x0-0.75)) ; tanh(12.00*(x0-0.85)) ; exp(-((x0-0.92)/0.12)**2) ; x0**3 ; 1.00/(1.00+180.00*(x0-0.92)**2)
```

### 17. HSTRICTV3D_GBNDSEDGE_0165 — boundary_layer

- status: `shape_ok_structure_miss`
- NMSE / sqrt(NMSE) / corr: `9.147970e-09` / `9.564502e-05` / `9.99999995e-01`
- structure recall / symbol recall: `0.0000e+00` / `2.5000e-01`
- missing required structure: `boundary`
- missing symbols: `boundary,exp,localized`

![HSTRICTV3D_GBNDSEDGE_0165](images/17_HSTRICTV3D_GBNDSEDGE_0165_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(27.42)*(-1.52*(exp(-(x/0.24)**2) - exp(-((1.00 - x)/0.24)**2)))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-104.94) + (209.92)*(x0) + (262.39)*(x0-0.50) + (-628.96)*((x0-0.50)**3) + (179.53)*(cos(1.00*pi*x0)) + (-0.00)*(x0**2) +
(158.70)*(1.00/(1.00+8.00*(x0-0.92)**2)) + (-158.76)*(1.00/(1.00+8.00*(x0-0.08)**2)) + (83.08)*(1.00/(1.00+8.00*(x0-0.15)**2)) +
(-83.05)*(1.00/(1.00+8.00*(x0-0.85)**2)) + (-10.46)*(1.00/(1.00+20.00*(x0-0.92)**2)) + (10.47)*(1.00/(1.00+20.00*(x0-0.08)**2)) +
(-0.01)*(cos(1.00*pi*x0*x0))
```

선택된 dictionary terms:

```text
x0 ; x0-0.50 ; (x0-0.50)**3 ; cos(1.00*pi*x0) ; x0**2 ; 1.00/(1.00+8.00*(x0-0.92)**2) ; 1.00/(1.00+8.00*(x0-0.08)**2) ; 1.00/(1.00+8.00*(x0-0.15)**2) ;
1.00/(1.00+8.00*(x0-0.85)**2) ; 1.00/(1.00+20.00*(x0-0.92)**2) ; 1.00/(1.00+20.00*(x0-0.08)**2) ; cos(1.00*pi*x0*x0)
```

### 18. HSTRICTV3D_GPRODSMIX_0197 — product_poly_fourier

- status: `partial_structure`
- NMSE / sqrt(NMSE) / corr: `2.144666e-08` / `1.464468e-04` / `9.99999981e-01`
- structure recall / symbol recall: `7.5000e-01` / `8.0000e-01`
- missing required structure: `sqrt`
- missing symbols: `sqrt`

![HSTRICTV3D_GPRODSMIX_0197](images/18_HSTRICTV3D_GPRODSMIX_0197_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(9298.45)*((sqrt(x + 0.00)*sqrt(1.00 - x + 0.00))*(0.61*(x - 0.50)**4)*(-1.18*sin(3.00*pi*x)))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-144704.65) + (-3188.81)*(sin(3.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) +
(-427.91)*(sin(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))) +
(845.22)*(sin(5.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) + (48523.66)*(cos(2.00*pi*x0)) +
(35705.37)*(exp(-((x0-0.50)/0.26)**2)) + (331968.55)*(1.00/(1.00+8.00*(x0-0.50)**2)) +
(-15144.58)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) + (-1192.76)*(1.00/(1.00+20.00*(x0-0.50)**2)) + (-126826.68)*(sin(1.00*pi*x0)) +
(11668.66)*(sin(3.00*pi*x0)) + (-34714.62)*(exp(-((x0-0.50)/0.18)**2)) +
(121.07)*(sin(5.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)))
```

선택된 dictionary terms:

```text
sin(3.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; sin(3.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2)) ;
sin(5.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; cos(2.00*pi*x0) ; exp(-((x0-0.50)/0.26)**2) ; 1.00/(1.00+8.00*(x0-0.50)**2) ;
exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2) ; 1.00/(1.00+20.00*(x0-0.50)**2) ; sin(1.00*pi*x0) ; sin(3.00*pi*x0) ; exp(-((x0-0.50)/0.18)**2) ;
sin(5.00*pi*x0)*(exp(-(x0/0.12)**2)+exp(-((1.00-x0)/0.12)**2))
```

### 19. HSTRICTV3D_GGAUSSGLOB_0070 — gaussian_mixture

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `4.532584e-08` / `2.128987e-04` / `9.99999920e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GGAUSSGLOB_0070](images/19_HSTRICTV3D_GGAUSSGLOB_0070_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(3.01)*(2.37*exp(-((x - 0.28)/0.24)**2) + 1.76*exp(-((x - 0.10)/0.22)**2) + 1.17*exp(-((x - 0.59)/0.22)**2))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-0.14) + (1.45)*(1.00/(1.00+8.00*(x0-0.25)**2)) + (-0.68)*(1.00/(1.00+20.00*(x0-0.25)**2)) + (5.27)*(exp(-((x0-0.25)/0.26)**2)) +
(10.23)*(1.00/(1.00+8.00*(x0-0.92)**2)) + (3.83)*(tanh(6.00*(x0-0.65))) + (8.83)*(1.00/(1.00+8.00*(x0-0.15)**2)) +
(3.48)*(tanh(6.00*(x0-0.50))) + (-10.22)*(x0**2) + (-12.56)*(exp(-((x0-0.85)/0.26)**2)) + (1.23)*(1.00/(1.00+8.00*(x0-0.85)**2)) +
(1.50)*(cos(1.00*pi*x0*x0)) + (2.19)*(1.00/(1.00+20.00*(x0-0.85)**2))
```

선택된 dictionary terms:

```text
1.00/(1.00+8.00*(x0-0.25)**2) ; 1.00/(1.00+20.00*(x0-0.25)**2) ; exp(-((x0-0.25)/0.26)**2) ; 1.00/(1.00+8.00*(x0-0.92)**2) ; tanh(6.00*(x0-0.65)) ;
1.00/(1.00+8.00*(x0-0.15)**2) ; tanh(6.00*(x0-0.50)) ; x0**2 ; exp(-((x0-0.85)/0.26)**2) ; 1.00/(1.00+8.00*(x0-0.85)**2) ; cos(1.00*pi*x0*x0) ;
1.00/(1.00+20.00*(x0-0.85)**2)
```

### 20. HSTRICTV3D_GBNDSMIX_0255 — boundary_layer

- status: `partial_structure`
- NMSE / sqrt(NMSE) / corr: `1.179747e-07` / `3.434745e-04` / `9.99999912e-01`
- structure recall / symbol recall: `5.0000e-01` / `8.7500e-01`
- missing required structure: `boundary`
- missing symbols: `boundary`

![HSTRICTV3D_GBNDSMIX_0255](images/20_HSTRICTV3D_GBNDSMIX_0255_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(195.27)*(0.45*exp(-((1.00 - x)/0.27)**2)*sin(2.00*pi*x))
```

dictionary proposal f(x), 표시용 반올림:

```text
(0.06) + (51.53)*(sin(2.00*pi*x0)*exp(-((x0-0.92)/0.18)**2)) + (44.24)*(sin(2.00*pi*x0)*exp(-((x0-0.92)/0.26)**2)) +
(-2.30)*(1.00/(1.00+90.00*(x0-0.85)**2)) + (-19.21)*(exp(-((x0-0.85)/0.18)**2)) + (-0.32)*(1.00/(1.00+45.00*(x0-0.85)**2)) +
(49.19)*(exp(-((x0-0.85)/0.12)**2)) + (-29.94)*(sin(2.00*pi*x0)*exp(-((x0-0.85)/0.18)**2)) +
(2.76)*(sin(3.00*pi*x0)*exp(-((x0-0.85)/0.18)**2)) + (21.25)*(sin(2.00*pi*x0)*exp(-((x0-0.85)/0.12)**2)) +
(-0.04)*(1.00/(1.00+180.00*(x0-0.85)**2)) + (-33.84)*(sin(3.00*pi*x0)*exp(-((x0-0.92)/0.26)**2)) +
(11.12)*(sin(3.00*pi*x0)*exp(-((x0-0.85)/0.26)**2))
```

선택된 dictionary terms:

```text
sin(2.00*pi*x0)*exp(-((x0-0.92)/0.18)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.92)/0.26)**2) ; 1.00/(1.00+90.00*(x0-0.85)**2) ; exp(-((x0-0.85)/0.18)**2) ;
1.00/(1.00+45.00*(x0-0.85)**2) ; exp(-((x0-0.85)/0.12)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.85)/0.18)**2) ; sin(3.00*pi*x0)*exp(-((x0-0.85)/0.18)**2) ;
sin(2.00*pi*x0)*exp(-((x0-0.85)/0.12)**2) ; 1.00/(1.00+180.00*(x0-0.85)**2) ; sin(3.00*pi*x0)*exp(-((x0-0.92)/0.26)**2) ;
sin(3.00*pi*x0)*exp(-((x0-0.85)/0.26)**2)
```

### 21. HSTRICTV3D_GSTEPSGLOB_0143 — smooth_step_combo

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `1.239965e-07` / `3.521314e-04` / `9.99999746e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GSTEPSGLOB_0143](images/21_HSTRICTV3D_GSTEPSGLOB_0143_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(3.12)*(-1.11*(1.00/(1.00 + exp(-26.38*(x - 0.25)))) - 1.47*(1.00/(1.00 + exp(-9.33*(x - 0.43)))))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-18.29) + (-9.16)*(1.00/(1.00+20.00*(x0-0.08)**2)) + (-5.73)*(tanh(6.00*(x0-0.35))) + (-30.35)*(exp(-((x0-0.08)/0.26)**2)) +
(158.90)*(1.00/(1.00+8.00*(x0-0.08)**2)) + (15.02)*(tanh(6.00*(x0-0.25))) + (110.77)*(1.00/(1.00+20.00*(x0-0.15)**2)) +
(0.57)*(exp(-((x0-0.15)/0.26)**2)) + (0.26)*(tanh(12.00*(x0-0.35))) + (-18.63)*(1.00/(1.00+45.00*(x0-0.15)**2)) +
(-5.58)*(1.00/(1.00+45.00*(x0-0.08)**2)) + (-8.80)*(exp(-((x0-0.15)/0.18)**2)) + (-174.34)*(1.00/(1.00+8.00*(x0-0.15)**2))
```

선택된 dictionary terms:

```text
1.00/(1.00+20.00*(x0-0.08)**2) ; tanh(6.00*(x0-0.35)) ; exp(-((x0-0.08)/0.26)**2) ; 1.00/(1.00+8.00*(x0-0.08)**2) ; tanh(6.00*(x0-0.25)) ;
1.00/(1.00+20.00*(x0-0.15)**2) ; exp(-((x0-0.15)/0.26)**2) ; tanh(12.00*(x0-0.35)) ; 1.00/(1.00+45.00*(x0-0.15)**2) ; 1.00/(1.00+45.00*(x0-0.08)**2) ;
exp(-((x0-0.15)/0.18)**2) ; 1.00/(1.00+8.00*(x0-0.15)**2)
```

### 22. HSTRICTV3D_GBNDSEDGE_0188 — boundary_layer

- status: `partial_structure`
- NMSE / sqrt(NMSE) / corr: `2.278424e-07` / `4.773284e-04` / `9.99999860e-01`
- structure recall / symbol recall: `5.0000e-01` / `8.7500e-01`
- missing required structure: `boundary`
- missing symbols: `boundary`

![HSTRICTV3D_GBNDSEDGE_0188](images/22_HSTRICTV3D_GBNDSEDGE_0188_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(39.57)*(1.07*exp(-((1.00 - x)/0.13)**2)*sin(3.00*pi*x))
```

dictionary proposal f(x), 표시용 반올림:

```text
(0.01) + (9.90)*(1.00/(1.00+180.00*(x0-0.92)**2)) + (599.52)*(exp(-((x0-0.92)/0.07)**2)) +
(38.00)*(sin(5.00*pi*x0)*exp(-((x0-0.92)/0.12)**2)) + (35.47)*(exp(-((x0-0.92)/0.12)**2)) +
(620.60)*(sin(3.00*pi*x0)*exp(-((x0-0.92)/0.07)**2)) + (11.81)*(cos(2.00*pi*x0)*exp(-((x0-0.85)/0.12)**2)) +
(1124.47)*(sin(2.00*pi*x0)*exp(-((x0-0.92)/0.07)**2)) + (-20.56)*(sin(5.00*pi*x0)*exp(-((x0-0.92)/0.07)**2)) +
(-5.27)*(1.00/(1.00+90.00*(x0-0.92)**2)) + (-0.33)*(cos(2.00*pi*x0)*exp(-((x0-0.85)/0.18)**2)) +
(-520.03)*(cos(2.00*pi*x0)*exp(-((x0-0.92)/0.07)**2)) + (-80.56)*(cos(2.00*pi*x0)*exp(-((x0-0.92)/0.12)**2))
```

선택된 dictionary terms:

```text
1.00/(1.00+180.00*(x0-0.92)**2) ; exp(-((x0-0.92)/0.07)**2) ; sin(5.00*pi*x0)*exp(-((x0-0.92)/0.12)**2) ; exp(-((x0-0.92)/0.12)**2) ;
sin(3.00*pi*x0)*exp(-((x0-0.92)/0.07)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.85)/0.12)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.92)/0.07)**2) ;
sin(5.00*pi*x0)*exp(-((x0-0.92)/0.07)**2) ; 1.00/(1.00+90.00*(x0-0.92)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.85)/0.18)**2) ;
cos(2.00*pi*x0)*exp(-((x0-0.92)/0.07)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.92)/0.12)**2)
```

### 23. HSTRICTV3D_GCOMPSMIX_0152 — nested_trig_modulation

- status: `partial_structure`
- NMSE / sqrt(NMSE) / corr: `3.072073e-07` / `5.542629e-04` / `9.99999844e-01`
- structure recall / symbol recall: `6.6667e-01` / `8.0000e-01`
- missing required structure: `nested_trig`
- missing symbols: `nested_trig`

![HSTRICTV3D_GCOMPSMIX_0152](images/23_HSTRICTV3D_GCOMPSMIX_0152_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(19.85)*((-1.51*sin(7.00*pi*x + 1.01*sin(2.00*pi*x))) + -0.57*(x - 0.50)**2)
```

dictionary proposal f(x), 표시용 반올림:

```text
(4.70) + (-7.36)*(cos(6.00*pi*x0)) + (40.21)*(sin(7.00*pi*x0)) + (98.57)*(sin(5.00*pi*x0)*exp(-((x0-0.50)/0.26)**2)) +
(3.67)*(sin(9.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) + (-97.86)*(sin(5.00*pi*x0)*exp(-((x0-0.50)/0.18)**2)) +
(-0.00)*(sin(5.00*pi*x0*x0)) + (-4.05)*(sin(7.00*pi*x0)*exp(-((x0-0.50)/0.26)**2)) +
(-80.41)*(sin(7.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) + (-30.28)*(sin(7.00*pi*x0)*exp(-((x0-0.65)/0.26)**2)) +
(-30.28)*(sin(7.00*pi*x0)*exp(-((x0-0.35)/0.26)**2)) + (9.57)*(sin(5.00*pi*x0)*exp(-((x0-0.50)/0.12)**2)) +
(0.00)*(sin(5.00*pi*x0)*exp(-((x0-0.35)/0.26)**2))
```

선택된 dictionary terms:

```text
cos(6.00*pi*x0) ; sin(7.00*pi*x0) ; sin(5.00*pi*x0)*exp(-((x0-0.50)/0.26)**2) ; sin(9.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ;
sin(5.00*pi*x0)*exp(-((x0-0.50)/0.18)**2) ; sin(5.00*pi*x0*x0) ; sin(7.00*pi*x0)*exp(-((x0-0.50)/0.26)**2) ;
sin(7.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; sin(7.00*pi*x0)*exp(-((x0-0.65)/0.26)**2) ; sin(7.00*pi*x0)*exp(-((x0-0.35)/0.26)**2) ;
sin(5.00*pi*x0)*exp(-((x0-0.50)/0.12)**2) ; sin(5.00*pi*x0)*exp(-((x0-0.35)/0.26)**2)
```

### 24. HSTRICTV3D_GRATSGLOB_0021 — rational_mixture

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `3.191029e-07` / `5.648919e-04` / `9.99999179e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GRATSGLOB_0021](images/24_HSTRICTV3D_GRATSGLOB_0021_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(49.63)*(-0.62/(1.00 + 10.61*(x - 0.27)**2))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-14.06) + (-10.11)*(1.00/(1.00+8.00*(x0-0.25)**2)) + (-1.61)*(1.00/(1.00+20.00*(x0-0.25)**2)) + (-9.58)*(exp(-((x0-0.25)/0.26)**2)) +
(2.92)*(tanh(6.00*(x0-0.65))) + (-0.50)*(1.00/(1.00+45.00*(x0-0.25)**2)) + (-8.50)*(exp(-((x0-0.85)/0.26)**2)) +
(-20.79)*(1.00/(1.00+8.00*(x0-0.35)**2)) + (-0.27)*(tanh(12.00*(x0-0.50))) + (-1.35)*(tanh(6.00*(x0-0.50))) +
(38.11)*(1.00/(1.00+8.00*(x0-0.92)**2)) + (15.17)*(cos(1.00*pi*x0*x0)) + (2.72)*(sin(2.00*pi*x0))
```

선택된 dictionary terms:

```text
1.00/(1.00+8.00*(x0-0.25)**2) ; 1.00/(1.00+20.00*(x0-0.25)**2) ; exp(-((x0-0.25)/0.26)**2) ; tanh(6.00*(x0-0.65)) ; 1.00/(1.00+45.00*(x0-0.25)**2) ;
exp(-((x0-0.85)/0.26)**2) ; 1.00/(1.00+8.00*(x0-0.35)**2) ; tanh(12.00*(x0-0.50)) ; tanh(6.00*(x0-0.50)) ; 1.00/(1.00+8.00*(x0-0.92)**2) ; cos(1.00*pi*x0*x0) ;
sin(2.00*pi*x0)
```

### 25. HSTRICTV3D_GENVFSLOC_0173 — localized_wave_packet

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `3.996279e-07` / `6.321613e-04` / `9.99999781e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GENVFSLOC_0173](images/25_HSTRICTV3D_GENVFSLOC_0173_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(40.75)*(-2.40*exp(-((x - 0.15)/0.04)**2)*1.00*cos(2.00*pi*x))
```

dictionary proposal f(x), 표시용 반올림:

```text
(0.00) + (2890.57)*(cos(7.00*pi*x0)*exp(-((x0-0.15)/0.04)**2)) + (-314314.32)*(cos(2.00*pi*x0)*exp(-((x0-0.15)/0.04)**2)) +
(363612.81)*(sin(3.00*pi*x0)*exp(-((x0-0.15)/0.04)**2)) + (287123.93)*(exp(-((x0-0.15)/0.04)**2)) +
(13.00)*(cos(7.00*pi*x0)*exp(-((x0-0.15)/0.07)**2)) + (-533944.26)*(sin(2.00*pi*x0)*exp(-((x0-0.15)/0.04)**2)) +
(-11199.38)*(sin(5.00*pi*x0)*exp(-((x0-0.15)/0.04)**2)) + (-736.97)*(sin(9.00*pi*x0)*exp(-((x0-0.15)/0.04)**2)) +
(0.87)*(cos(7.00*pi*x0)*exp(-((x0-0.15)/0.12)**2)) + (27497.39)*(cos(5.00*pi*x0)*exp(-((x0-0.15)/0.04)**2)) +
(0.29)*(sin(3.00*pi*x0)*exp(-((x0-0.15)/0.07)**2)) + (-23.50)*(exp(-((x0-0.15)/0.07)**2))
```

선택된 dictionary terms:

```text
cos(7.00*pi*x0)*exp(-((x0-0.15)/0.04)**2) ; cos(2.00*pi*x0)*exp(-((x0-0.15)/0.04)**2) ; sin(3.00*pi*x0)*exp(-((x0-0.15)/0.04)**2) ; exp(-((x0-0.15)/0.04)**2) ;
cos(7.00*pi*x0)*exp(-((x0-0.15)/0.07)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.15)/0.04)**2) ; sin(5.00*pi*x0)*exp(-((x0-0.15)/0.04)**2) ;
sin(9.00*pi*x0)*exp(-((x0-0.15)/0.04)**2) ; cos(7.00*pi*x0)*exp(-((x0-0.15)/0.12)**2) ; cos(5.00*pi*x0)*exp(-((x0-0.15)/0.04)**2) ;
sin(3.00*pi*x0)*exp(-((x0-0.15)/0.07)**2) ; exp(-((x0-0.15)/0.07)**2)
```

### 26. HSTRICTV3D_GSQRTSGLOB_0019 — sqrt_boundary_mix

- status: `shape_ok_structure_miss`
- NMSE / sqrt(NMSE) / corr: `4.593521e-07` / `6.777552e-04` / `9.99997843e-01`
- structure recall / symbol recall: `0.0000e+00` / `0.0000e+00`
- missing required structure: `sqrt`
- missing symbols: `sqrt`

![HSTRICTV3D_GSQRTSGLOB_0019](images/26_HSTRICTV3D_GSQRTSGLOB_0019_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(210.89)*(1.00*sqrt(1.00 - x + 0.00) - 0.77*sqrt(1.00 - x + 0.00))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-227.84) + (596.30)*(x0**2) + (-119.05)*(x0) + (-5.13)*(x0-0.50) + (895.27)*(1.00/(1.00+8.00*(x0-0.92)**2)) + (-213.82)*(x0**3) +
(87.38)*(cos(1.00*pi*x0*x0)) + (143.80)*(cos(1.00*pi*x0)) + (-122.92)*(1.00/(1.00+20.00*(x0-0.92)**2)) + (13.72)*(tanh(6.00*(x0-0.65))) +
(-356.29)*(1.00/(1.00+8.00*(x0-0.85)**2)) + (-175.70)*(x0**4) + (-84.62)*(exp(-((x0-0.92)/0.26)**2))
```

선택된 dictionary terms:

```text
x0**2 ; x0 ; x0-0.50 ; 1.00/(1.00+8.00*(x0-0.92)**2) ; x0**3 ; cos(1.00*pi*x0*x0) ; cos(1.00*pi*x0) ; 1.00/(1.00+20.00*(x0-0.92)**2) ; tanh(6.00*(x0-0.65)) ;
1.00/(1.00+8.00*(x0-0.85)**2) ; x0**4 ; exp(-((x0-0.92)/0.26)**2)
```

### 27. HSTRICTV3D_GENVFSLOC_0265 — localized_wave_packet

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `4.658904e-07` / `6.825617e-04` / `9.99999727e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GENVFSLOC_0265](images/27_HSTRICTV3D_GENVFSLOC_0265_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(40.00)*(1.79*exp(-((x - 0.74)/0.13)**2)*1.00*sin(3.00*pi*x))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-0.01) + (86.19)*(sin(3.00*pi*x0)*exp(-((x0-0.75)/0.12)**2)) + (-1.85)*(sin(3.00*pi*x0)*exp(-((x0-0.75)/0.18)**2)) +
(-18.76)*(cos(5.00*pi*x0)*exp(-((x0-0.75)/0.12)**2)) + (18.28)*(sin(3.00*pi*x0)*exp(-((x0-0.75)/0.07)**2)) +
(5.94)*(cos(5.00*pi*x0)*exp(-((x0-0.75)/0.18)**2)) + (1.52)*(sin(2.00*pi*x0)*exp(-((x0-0.85)/0.18)**2)) +
(-8.33)*(cos(5.00*pi*x0)*exp(-((x0-0.75)/0.07)**2)) + (-4.08)*(sin(3.00*pi*x0)*exp(-((x0-0.75)/0.26)**2)) +
(6.98)*(sin(2.00*pi*x0)*exp(-((x0-0.85)/0.12)**2)) + (15.73)*(sin(3.00*pi*x0)*exp(-((x0-0.85)/0.26)**2)) +
(12.68)*(sin(2.00*pi*x0)*exp(-((x0-0.92)/0.26)**2)) + (-1.52)*(cos(5.00*pi*x0)*exp(-((x0-0.75)/0.26)**2))
```

선택된 dictionary terms:

```text
sin(3.00*pi*x0)*exp(-((x0-0.75)/0.12)**2) ; sin(3.00*pi*x0)*exp(-((x0-0.75)/0.18)**2) ; cos(5.00*pi*x0)*exp(-((x0-0.75)/0.12)**2) ;
sin(3.00*pi*x0)*exp(-((x0-0.75)/0.07)**2) ; cos(5.00*pi*x0)*exp(-((x0-0.75)/0.18)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.85)/0.18)**2) ;
cos(5.00*pi*x0)*exp(-((x0-0.75)/0.07)**2) ; sin(3.00*pi*x0)*exp(-((x0-0.75)/0.26)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.85)/0.12)**2) ;
sin(3.00*pi*x0)*exp(-((x0-0.85)/0.26)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.92)/0.26)**2) ; cos(5.00*pi*x0)*exp(-((x0-0.75)/0.26)**2)
```

### 28. HSTRICTV3D_GGAUSSLOC_0138 — gaussian_mixture

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `4.814381e-07` / `6.938574e-04` / `9.99999715e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GGAUSSLOC_0138](images/28_HSTRICTV3D_GGAUSSLOC_0138_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(66.29)*(-0.79*exp(-((x - 0.84)/0.06)**2))
```

dictionary proposal f(x), 표시용 반올림:

```text
(0.01) + (-46.27)*(sin(3.00*pi*x0)*exp(-((x0-0.85)/0.07)**2)) + (-2.47)*(sin(2.00*pi*x0)*exp(-((x0-0.85)/0.07)**2)) +
(16.33)*(exp(-((x0-0.85)/0.07)**2)) + (-9409.92)*(sin(2.00*pi*x0)*exp(-((x0-0.85)/0.04)**2)) + (-6089.16)*(exp(-((x0-0.85)/0.04)**2)) +
(-5139.75)*(sin(3.00*pi*x0)*exp(-((x0-0.85)/0.04)**2)) + (3.23)*(sin(3.00*pi*x0)*exp(-((x0-0.85)/0.12)**2)) +
(-0.42)*(1.00/(1.00+180.00*(x0-0.85)**2)) + (5751.74)*(cos(2.00*pi*x0)*exp(-((x0-0.85)/0.04)**2)) +
(16.48)*(cos(7.00*pi*x0)*exp(-((x0-0.85)/0.07)**2)) + (182.54)*(cos(5.00*pi*x0)*exp(-((x0-0.85)/0.04)**2)) +
(-0.67)*(sin(3.00*pi*x0)*exp(-((x0-0.85)/0.18)**2))
```

선택된 dictionary terms:

```text
sin(3.00*pi*x0)*exp(-((x0-0.85)/0.07)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.85)/0.07)**2) ; exp(-((x0-0.85)/0.07)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.85)/0.04)**2) ;
exp(-((x0-0.85)/0.04)**2) ; sin(3.00*pi*x0)*exp(-((x0-0.85)/0.04)**2) ; sin(3.00*pi*x0)*exp(-((x0-0.85)/0.12)**2) ; 1.00/(1.00+180.00*(x0-0.85)**2) ;
cos(2.00*pi*x0)*exp(-((x0-0.85)/0.04)**2) ; cos(7.00*pi*x0)*exp(-((x0-0.85)/0.07)**2) ; cos(5.00*pi*x0)*exp(-((x0-0.85)/0.04)**2) ;
sin(3.00*pi*x0)*exp(-((x0-0.85)/0.18)**2)
```

### 29. HSTRICTV3D_GSTEPSLOC_0125 — smooth_step_combo

- status: `strong_symbolic_structure`
- NMSE / sqrt(NMSE) / corr: `6.750888e-07` / `8.216379e-04` / `9.99999584e-01`
- structure recall / symbol recall: `1.0000e+00` / `1.0000e+00`
- missing required structure: `없음`
- missing symbols: `없음`

![HSTRICTV3D_GSTEPSLOC_0125](images/29_HSTRICTV3D_GSTEPSLOC_0125_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(166.71)*(1.15*((1.00/(1.00 + exp(-29.84*(x - 0.21)))) - (1.00/(1.00 + exp(-37.32*(x - 0.27)))) ))
```

dictionary proposal f(x), 표시용 반올림:

```text
(0.01) + (17.29)*(sin(3.00*pi*x0)*exp(-((x0-0.25)/0.07)**2)) + (97.00)*(exp(-((x0-0.25)/0.07)**2)) +
(-72.92)*(sin(2.00*pi*x0)*exp(-((x0-0.25)/0.07)**2)) + (16.01)*(sin(3.00*pi*x0)*exp(-((x0-0.25)/0.12)**2)) +
(-0.42)*(1.00/(1.00+180.00*(x0-0.25)**2)) + (-23.14)*(cos(5.00*pi*x0)*exp(-((x0-0.25)/0.07)**2)) +
(-16.28)*(sin(2.00*pi*x0)*exp(-((x0-0.25)/0.12)**2)) + (63.67)*(sin(3.00*pi*x0)*exp(-((x0-0.25)/0.04)**2)) +
(20.67)*(exp(-((x0-0.25)/0.12)**2)) + (-45.53)*(exp(-((x0-0.25)/0.04)**2)) + (35.30)*(sin(2.00*pi*x0)*exp(-((x0-0.25)/0.04)**2)) +
(31.77)*(cos(5.00*pi*x0)*exp(-((x0-0.25)/0.04)**2))
```

선택된 dictionary terms:

```text
sin(3.00*pi*x0)*exp(-((x0-0.25)/0.07)**2) ; exp(-((x0-0.25)/0.07)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.25)/0.07)**2) ; sin(3.00*pi*x0)*exp(-((x0-0.25)/0.12)**2) ;
1.00/(1.00+180.00*(x0-0.25)**2) ; cos(5.00*pi*x0)*exp(-((x0-0.25)/0.07)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.25)/0.12)**2) ;
sin(3.00*pi*x0)*exp(-((x0-0.25)/0.04)**2) ; exp(-((x0-0.25)/0.12)**2) ; exp(-((x0-0.25)/0.04)**2) ; sin(2.00*pi*x0)*exp(-((x0-0.25)/0.04)**2) ;
cos(5.00*pi*x0)*exp(-((x0-0.25)/0.04)**2)
```

### 30. HSTRICTV3D_GSQRTSGLOB_0031 — sqrt_boundary_mix

- status: `partial_structure`
- NMSE / sqrt(NMSE) / corr: `7.789435e-07` / `8.825778e-04` / `9.99998284e-01`
- structure recall / symbol recall: `5.0000e-01` / `8.0000e-01`
- missing required structure: `sqrt`
- missing symbols: `sqrt`

![HSTRICTV3D_GSQRTSGLOB_0031](images/30_HSTRICTV3D_GSQRTSGLOB_0031_true_vs_proposal.png)

정답 f(x), 표시용 반올림:

```text
(35.80)*((1.68*sqrt(x + 0.00))*sin(1.00*pi*x))
```

dictionary proposal f(x), 표시용 반올림:

```text
(-236.50) + (127.91)*(sin(1.00*pi*x0)) + (556.26)*((x0-0.50)**2) + (-7.37)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) +
(19.25)*(cos(2.00*pi*x0)) + (244.24)*(1.00/(1.00+8.00*(x0-0.50)**2)) + (3.87)*(1.00/(1.00+8.00*(x0-0.65)**2)) +
(-81.83)*(exp(-((x0-0.50)/0.26)**2)) + (-16.59)*(exp(-((x0-0.65)/0.26)**2)) + (-8.85)*(1.00/(1.00+20.00*(x0-0.50)**2)) +
(11.26)*(1.00/(1.00+20.00*(x0-0.65)**2)) + (5.34)*(cos(2.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2))) +
(25.00)*(sin(1.00*pi*x0*x0))
```

선택된 dictionary terms:

```text
sin(1.00*pi*x0) ; (x0-0.50)**2 ; exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2) ; cos(2.00*pi*x0) ; 1.00/(1.00+8.00*(x0-0.50)**2) ; 1.00/(1.00+8.00*(x0-0.65)**2)
; exp(-((x0-0.50)/0.26)**2) ; exp(-((x0-0.65)/0.26)**2) ; 1.00/(1.00+20.00*(x0-0.50)**2) ; 1.00/(1.00+20.00*(x0-0.65)**2) ;
cos(2.00*pi*x0)*(exp(-(x0/0.20)**2)+exp(-((1.00-x0)/0.20)**2)) ; sin(1.00*pi*x0*x0)
```

## 생성 파일

- `heat_f_recovery_nmse_le_1e-6_rows.csv`: 선택된 30개 케이스의 수치/수식/이미지 경로.
- `heat_f_recovery_nmse_le_1e-6_rows.json`: 같은 내용의 JSON.
- `images/*.png`: 케이스별 정답 f(x) vs proposal f(x) 그래프.
- `005_HEAT_F_RECOVERY_NMSE_LE_1E-6_VISUALS.pdf`: 이 보고서를 PDF로 묶은 파일입니다.
