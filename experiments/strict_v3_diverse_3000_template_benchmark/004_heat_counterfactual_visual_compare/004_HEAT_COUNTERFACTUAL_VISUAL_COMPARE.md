# Heat 데이터: f(x)를 넣었을 때와 f=0일 때의 차이 비교

이 문서는 생성된 heat 데이터 300개 중 10개를 골라, 실제로 외력 함수 `f(x)`가 해(solution)를 얼마나 바꾸는지 눈으로 확인하기 위한 보고서입니다.

비교 방법은 단순합니다. 같은 초기조건, 같은 경계조건, 같은 PDE 설정을 그대로 두고, 아래 두 경우만 비교했습니다.

- `U_f`: 생성된 외력 함수 `f(x)`를 넣어서 푼 해입니다. 즉 `f ≠ 0`인 원래 데이터입니다.
- `U_0`: 외력만 제거해서 `f(x)=0`으로 다시 푼 비교용 해입니다.
- 두 그림이 확실히 다르면, 이 데이터에서는 `f(x)`가 PDE 해에 실제로 의미 있는 변화를 만든다는 뜻입니다.

- 데이터 위치: `data/benchmarks/strict_v3_diverse_300x2/heat`
- 그림 범위: 전체 시간 구간 `t ∈ [0, 10]`입니다.
- 각 케이스에서 `U_f`와 `U_0`는 같은 색 범위를 써서 바로 비교할 수 있게 했습니다.
- `U_0`는 파일에 저장돼 있던 것이 아니라, 저장된 metadata의 같은 초기조건/경계조건/PDE/grid로 다시 계산했습니다.

## 이름과 약어 뜻

- `PDE`: partial differential equation, 즉 편미분방정식입니다. 여기서는 heat equation 데이터를 뜻합니다.
- `u(t, x)`: 시간 `t`, 공간 위치 `x`에서의 해 값입니다.
- `케이스`: 한 개의 생성 샘플입니다. 예를 들어 `HSTRICTV3D_GSTEPSMIX_0071` 같은 이름은 샘플을 구분하기 위한 ID입니다.
- `함수 종류`: `smooth_step_combo`, `gaussian_mixture`처럼 외력 함수 `f(x)`를 만든 내부 family 이름입니다.
- `버킷`: `GSTEP/SMIX`처럼 benchmark가 다양하게 섞였는지 확인하기 위한 내부 분류입니다. 앞쪽은 symbolic grammar, 뒤쪽은 함수 모양/위치 분류입니다.
- `외력 스케일 배수`: 생성 후 외력 효과가 충분히 커지도록 `f(x)` 전체에 곱한 배수입니다.
- 각 케이스의 수식은 읽기 쉽게 표시용으로 소수 둘째 자리까지 반올림했습니다. 정확한 원식은 JSON 파일의 `scaled_f_expr`에 남겨두었습니다.

## 그림 읽는 법

각 케이스의 그림은 네 칸입니다.

1. 왼쪽 위 `U_f`: 외력 `f(x)`를 넣었을 때의 해입니다.
2. 오른쪽 위 `U_0`: 외력을 0으로 없앴을 때의 해입니다.
3. 왼쪽 아래 `|U_f - U_0|`: 두 해가 얼마나 다른지 절댓값으로 표시한 그림입니다. 밝을수록 차이가 큽니다.
4. 오른쪽 아래 `f(x)`: 그 케이스에서 실제로 사용한 외력 함수의 x 방향 모양입니다.

여기서 `x`는 공간 위치, `t`는 시간입니다. Heat equation은 시간에 따라 공간 분포 `u(t, x)`가 변하므로, 위 그림들은 `u(t, x)`를 시간-공간 heatmap으로 보여줍니다.

## 지표 뜻

| 지표 | 뜻 | 어떻게 해석하면 되는가 |
| --- | --- | --- |
| `f_rms` | 외력 함수 `f(x)`의 평균적인 크기입니다. RMS는 root mean square입니다. | 값이 클수록 외력 자체의 크기가 큽니다. 단, 해가 얼마나 달라지는지는 PDE/경계/위치에 따라 달라질 수 있습니다. |
| `effect_id` | 학습/기본 시간 구간인 `t ∈ [0, 1]`에서 `U_f`와 `U_0`의 상대 차이입니다. | 0이면 차이가 없고, 클수록 외력이 초반 해를 많이 바꿉니다. 이 데이터 생성에서는 최소 0.30 이상을 요구했습니다. |
| `effect_ood` | 전체 시간 구간 `t ∈ [0, 10]`에서 `U_f`와 `U_0`의 상대 차이입니다. | OOD는 더 긴 시간까지 본다는 뜻입니다. 값이 1 근처거나 그 이상이면 두 해가 매우 다르다고 보면 됩니다. |
| `late_ood` | OOD 구간의 후반부에서 본 상대 차이입니다. | 시간이 지난 뒤에도 외력 효과가 사라지지 않는지 보는 지표입니다. 이 데이터 생성에서는 최소 0.25 이상을 요구했습니다. |
| `final_ood` | 마지막 시간 slice, 즉 `t=10`에서만 본 상대 차이입니다. | 마지막 순간에 두 해가 얼마나 다른지 보여줍니다. |
| `diff_rms_ood` | 전체 시간 구간에서 `U_f - U_0` 차이의 RMS 크기입니다. | 해 값 단위로 본 평균적인 차이입니다. |
| `max_abs_diff` | 전체 시간 구간에서 `|U_f - U_0|`의 최댓값입니다. | 가장 크게 벌어진 지점의 차이입니다. |
| `initial-condition mismatch` | `t=0`에서 두 해가 같은 초기조건에서 시작했는지 확인한 값입니다. | `1e-15` 수준이면 수치 오차만 있고 같은 초기조건이라고 보면 됩니다. |

상대 차이 지표들은 모두 대략 `||U_f - U_0|| / max(||U_f||, ||U_0||)` 형태입니다. 그래서 0이면 동일, 0.3이면 꽤 보이는 차이, 1 근처 이상이면 두 해가 매우 다르다는 식으로 읽으면 됩니다.

## 수치 요약

| 케이스 | 함수 종류 | 버킷 | f RMS | ID 차이 | 전체 차이 | 후반 차이 | 마지막 차이 | 평균 차이 | 최대 차이 | 그림 |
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

## 케이스별 그림과 사용한 f(x) 식

### HSTRICTV3D_GSTEPSMIX_0071 — smooth_step_combo (GSTEP/SMIX)

- 외력 스케일 배수: `4.0`
- 외력 RMS 크기: `9.5380`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.3056` / `1.4824` / `1.4382`
- 전체 구간 평균 차이 / 최대 차이: `0.9530` / `2.2878`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `5.55e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(19.31)*(-1.15*(1/(1 + exp(-44.77*(x - 0.52)))) + 0.51*(1/(1 + exp(-38.42*(x - 0.61)))))`

![HSTRICTV3D_GSTEPSMIX_0071](images/HSTRICTV3D_GSTEPSMIX_0071_uf_vs_u0.png)

### HSTRICTV3D_GSQRTSMIX_0193 — sqrt_boundary_mix (GSQRT/SMIX)

- 외력 스케일 배수: `4.0`
- 외력 RMS 크기: `7.0768`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.3780` / `1.3907` / `1.3410`
- 전체 구간 평균 차이 / 최대 차이: `0.6399` / `1.6790`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `7.77e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(31.23)*((0.24*sqrt(x + 0.001) + 1.05*sqrt(x + 0.001)*(x - 0.50))*sin(2*pi*x))`

![HSTRICTV3D_GSQRTSMIX_0193](images/HSTRICTV3D_GSQRTSMIX_0193_uf_vs_u0.png)

### HSTRICTV3D_GENVFSLOC_0224 — localized_wave_packet (GENVF/SLOC)

- 외력 스케일 배수: `8.0`
- 외력 RMS 크기: `11.6625`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.3240` / `1.7003` / `1.6787`
- 전체 구간 평균 차이 / 최대 차이: `0.6239` / `1.5500`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `5.00e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(4403.18)*(1.27*exp(-((x - 0.36)/0.13)**2)*(x - 0.36)**2*sin(7*pi*x))`

![HSTRICTV3D_GENVFSLOC_0224](images/HSTRICTV3D_GENVFSLOC_0224_uf_vs_u0.png)

### HSTRICTV3D_GPRODSEDGE_0033 — product_poly_fourier (GPROD/SEDGE)

- 외력 스케일 배수: `4.0`
- 외력 RMS 크기: `1.4630`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.3696` / `1.3359` / `1.6167`
- 전체 구간 평균 차이 / 최대 차이: `0.0279` / `0.1136`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `5.27e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(1560.75)*((sqrt(x + 0.001)*sqrt(1 - x + 0.001))*(0.63*(x - 0.50)**4)*(-0.51*cos(5*pi*x)))`

![HSTRICTV3D_GPRODSEDGE_0033](images/HSTRICTV3D_GPRODSEDGE_0033_uf_vs_u0.png)

### HSTRICTV3D_GGAUSSLOC_0250 — gaussian_mixture (GGAUS/SLOC)

- 외력 스케일 배수: `16.0`
- 외력 RMS 크기: `22.3980`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.3327` / `1.4269` / `1.4052`
- 전체 구간 평균 차이 / 최대 차이: `1.7836` / `5.2581`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `2.22e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(47.33)*(-1.24*exp(-((x - 0.90)/0.12)**2))`

![HSTRICTV3D_GGAUSSLOC_0250](images/HSTRICTV3D_GGAUSSLOC_0250_uf_vs_u0.png)

### HSTRICTV3D_GCOMPSMIX_0084 — nested_trig_modulation (GCOMP/SMIX)

- 외력 스케일 배수: `8.0`
- 외력 RMS 크기: `13.8983`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.3373` / `1.3631` / `1.4540`
- 전체 구간 평균 차이 / 최대 차이: `0.4881` / `1.4940`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `5.55e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(9.98)*((-1.92*sin(6*pi*x + 0.31*cos(5*pi*x))) + 0.53*(x - 0.50)**2)`

![HSTRICTV3D_GCOMPSMIX_0084](images/HSTRICTV3D_GCOMPSMIX_0084_uf_vs_u0.png)

### HSTRICTV3D_GFOURSMIX_0290 — fourier_combo (GFOUR/SMIX)

- 외력 스케일 배수: `16.0`
- 외력 RMS 크기: `32.6554`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.5502` / `1.2081` / `1.3318`
- 전체 구간 평균 차이 / 최대 차이: `0.7824` / `1.8957`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `5.55e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(25.37)*(-1.09*cos(3*pi*x) + 0.36*cos(11*pi*x) + 1.40*sin(5*pi*x))`

![HSTRICTV3D_GFOURSMIX_0290](images/HSTRICTV3D_GFOURSMIX_0290_uf_vs_u0.png)

### HSTRICTV3D_GRATSGLOB_0075 — rational_mixture (GRAT/SGLOB)

- 외력 스케일 배수: `4.0`
- 외력 RMS 크기: `8.0221`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.3577` / `1.5129` / `1.4704`
- 전체 구간 평균 차이 / 최대 차이: `0.9775` / `2.5726`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `8.33e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(4.50)*(0.78/(1 + 93.05*(x - 0.62)**2) + 1.29/(1 + 41.41*(x - 0.44)**2) + 2.16/(1 + 7.46*(x - 0.32)**2) - 1.20/(1 + 12.99*(x - 0.70)**2))`

![HSTRICTV3D_GRATSGLOB_0075](images/HSTRICTV3D_GRATSGLOB_0075_uf_vs_u0.png)

### HSTRICTV3D_GBNDSEDGE_0288 — boundary_layer (GBND/SEDGE)

- 외력 스케일 배수: `16.0`
- 외력 RMS 크기: `12.9514`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.5300` / `1.4670` / `1.4446`
- 전체 구간 평균 차이 / 최대 차이: `0.5910` / `2.0442`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `2.78e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(36.75)*(2.08*exp(-((1 - x)/0.05)**2)*cos(2*pi*x))`

![HSTRICTV3D_GBNDSEDGE_0288](images/HSTRICTV3D_GBNDSEDGE_0288_uf_vs_u0.png)

### HSTRICTV3D_GCHIRPSLOC_0153 — chirp_phase (GCHIRP/SLOC)

- 외력 스케일 배수: `8.0`
- 외력 RMS 크기: `19.9502`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `0.5502` / `1.1998` / `1.2843`
- 전체 구간 평균 차이 / 최대 차이: `0.3424` / `1.0545`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `6.66e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(122.26)*(exp(-((x - 0.50)/0.15)**2)*(-0.53*cos(pi*(3*x + 3.34*x**2))))`

![HSTRICTV3D_GCHIRPSLOC_0153](images/HSTRICTV3D_GCHIRPSLOC_0153_uf_vs_u0.png)

## 생성 파일

- `heat_counterfactual_visual_compare_rows.csv`: 케이스별 수치값 표입니다.
- `heat_counterfactual_visual_compare_rows.json`: 같은 내용과 수식을 JSON으로 저장한 파일입니다.
- `images/*.png`: 케이스별 비교 그림입니다.
- `004_HEAT_COUNTERFACTUAL_VISUAL_COMPARE.pdf`: 이 보고서를 PDF로 묶은 파일입니다.
