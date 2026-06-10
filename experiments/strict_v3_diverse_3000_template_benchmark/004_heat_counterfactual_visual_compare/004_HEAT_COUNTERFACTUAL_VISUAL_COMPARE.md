# Heat 데이터: f(x)를 넣었을 때와 f=0일 때의 차이 비교

이 문서는 생성된 heat 데이터 300개를 `f(x)≠0` 해와 `f(x)=0` counterfactual 해의 차이로 정렬한 뒤, 차이가 가장 극심한 케이스를 골라 눈으로 확인하기 위한 보고서입니다.

- 진화/검토 예산: `50`
- 실제 검토 후보 수: `50` / 300
- 최종 그림 수: `10`
- 선택 점수: `effect_ood + late_ood + final_ood`입니다. 즉 전체 시간, 후반 시간, 마지막 시간에서 `U_f`와 `U_0`가 크게 갈라지는 케이스를 우선했습니다.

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
| `effect_id` | 학습/기본 시간 구간인 `t ∈ [0, 1]`에서 `U_f`와 `U_0`의 상대 차이입니다. | `0.0000e+00`이면 차이가 없고, 클수록 외력이 초반 해를 많이 바꿉니다. 이 데이터 생성에서는 최소 `3.0000e-01` 이상을 요구했습니다. |
| `effect_ood` | 전체 시간 구간 `t ∈ [0, 10]`에서 `U_f`와 `U_0`의 상대 차이입니다. | OOD는 더 긴 시간까지 본다는 뜻입니다. 값이 `1.0000e+00` 근처거나 그 이상이면 두 해가 매우 다르다고 보면 됩니다. |
| `late_ood` | OOD 구간의 후반부에서 본 상대 차이입니다. | 시간이 지난 뒤에도 외력 효과가 사라지지 않는지 보는 지표입니다. 이 데이터 생성에서는 최소 `2.5000e-01` 이상을 요구했습니다. |
| `final_ood` | 마지막 시간 slice, 즉 `t=10`에서만 본 상대 차이입니다. | 마지막 순간에 두 해가 얼마나 다른지 보여줍니다. |
| `diff_rms_ood` | 전체 시간 구간에서 `U_f - U_0` 차이의 RMS 크기입니다. | 해 값 단위로 본 평균적인 차이입니다. |
| `max_abs_diff` | 전체 시간 구간에서 `|U_f - U_0|`의 최댓값입니다. | 가장 크게 벌어진 지점의 차이입니다. |
| `initial-condition mismatch` | `t=0`에서 두 해가 같은 초기조건에서 시작했는지 확인한 값입니다. | `1.0000e-15` 수준이면 수치 오차만 있고 같은 초기조건이라고 보면 됩니다. |

상대 차이 지표들은 모두 대략 `||U_f - U_0|| / max(||U_f||, ||U_0||)` 형태입니다. 그래서 `0.0000e+00`이면 동일, `3.0000e-01`이면 꽤 보이는 차이, `1.0000e+00` 근처 이상이면 두 해가 매우 다르다는 식으로 읽으면 됩니다.

## 수치 요약

| 순위 | 케이스 | 함수 종류 | 버킷 | 선택 점수 | f RMS | ID 차이 | 전체 차이 | 후반 차이 | 마지막 차이 | 평균 차이 | 최대 차이 | 그림 |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | HSTRICTV3D_GENVFSLOC_0224 | localized_wave_packet | GENVF/SLOC | 4.9437e+00 | 1.1662e+01 | 3.2399e-01 | 1.7003e+00 | 1.6787e+00 | 1.5648e+00 | 6.2388e-01 | 1.5500e+00 | [png](images/HSTRICTV3D_GENVFSLOC_0224_uf_vs_u0.png) |
| 2 | HSTRICTV3D_GPRODSEDGE_0033 | product_poly_fourier | GPROD/SEDGE | 4.7397e+00 | 1.4630e+00 | 3.6960e-01 | 1.3359e+00 | 1.6167e+00 | 1.7870e+00 | 2.7866e-02 | 1.1363e-01 | [png](images/HSTRICTV3D_GPRODSEDGE_0033_uf_vs_u0.png) |
| 3 | HSTRICTV3D_GPOLYSMIX_0077 | poly_centered | GPOLY/SMIX | 4.5912e+00 | 5.9456e+00 | 3.0515e-01 | 1.6043e+00 | 1.5702e+00 | 1.4167e+00 | 5.1611e-01 | 1.3956e+00 | [png](images/HSTRICTV3D_GPOLYSMIX_0077_uf_vs_u0.png) |
| 4 | HSTRICTV3D_GRATSGLOB_0075 | rational_mixture | GRAT/SGLOB | 4.3842e+00 | 8.0221e+00 | 3.5769e-01 | 1.5129e+00 | 1.4704e+00 | 1.4009e+00 | 9.7751e-01 | 2.5726e+00 | [png](images/HSTRICTV3D_GRATSGLOB_0075_uf_vs_u0.png) |
| 5 | HSTRICTV3D_GMSCLSLOC_0198 | multiscale_hybrid | GMSCL/SLOC | 4.3534e+00 | 1.0156e+01 | 5.0200e-01 | 1.4659e+00 | 1.4548e+00 | 1.4327e+00 | 4.7180e-01 | 1.2584e+00 | [png](images/HSTRICTV3D_GMSCLSLOC_0198_uf_vs_u0.png) |
| 6 | HSTRICTV3D_GBNDSEDGE_0288 | boundary_layer | GBND/SEDGE | 4.2904e+00 | 1.2951e+01 | 5.2995e-01 | 1.4670e+00 | 1.4446e+00 | 1.3788e+00 | 5.9096e-01 | 2.0442e+00 | [png](images/HSTRICTV3D_GBNDSEDGE_0288_uf_vs_u0.png) |
| 7 | HSTRICTV3D_GCOMPSMIX_0084 | nested_trig_modulation | GCOMP/SMIX | 4.2660e+00 | 1.3898e+01 | 3.3734e-01 | 1.3631e+00 | 1.4540e+00 | 1.4489e+00 | 4.8805e-01 | 1.4940e+00 | [png](images/HSTRICTV3D_GCOMPSMIX_0084_uf_vs_u0.png) |
| 8 | HSTRICTV3D_GSTEPSMIX_0071 | smooth_step_combo | GSTEP/SMIX | 4.2640e+00 | 9.5380e+00 | 3.0556e-01 | 1.4824e+00 | 1.4382e+00 | 1.3434e+00 | 9.5296e-01 | 2.2878e+00 | [png](images/HSTRICTV3D_GSTEPSMIX_0071_uf_vs_u0.png) |
| 9 | HSTRICTV3D_GGAUSSLOC_0250 | gaussian_mixture | GGAUS/SLOC | 4.1735e+00 | 2.2398e+01 | 3.3273e-01 | 1.4269e+00 | 1.4052e+00 | 1.3415e+00 | 1.7836e+00 | 5.2581e+00 | [png](images/HSTRICTV3D_GGAUSSLOC_0250_uf_vs_u0.png) |
| 10 | HSTRICTV3D_GMSCLSOSC_0162 | multiscale_hybrid | GMSCL/SOSC | 4.1542e+00 | 5.7929e+00 | 4.1724e-01 | 1.4026e+00 | 1.3871e+00 | 1.3645e+00 | 6.6554e-01 | 1.8534e+00 | [png](images/HSTRICTV3D_GMSCLSOSC_0162_uf_vs_u0.png) |

## 케이스별 그림과 사용한 f(x) 식

### HSTRICTV3D_GENVFSLOC_0224 — localized_wave_packet (GENVF/SLOC)

- 선택 순위 / 선택 점수: `1` / `4.9437e+00`
- 외력 스케일 배수: `8.0000e+00`
- 외력 RMS 크기: `1.1662e+01`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `3.2399e-01` / `1.7003e+00` / `1.6787e+00`
- 전체 구간 평균 차이 / 최대 차이: `6.2388e-01` / `1.5500e+00`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `4.9960e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(4403.18)*(1.27*exp(-((x - 0.36)/0.13)**2)*(x - 0.36)**2*sin(7.00*pi*x))`

![HSTRICTV3D_GENVFSLOC_0224](images/HSTRICTV3D_GENVFSLOC_0224_uf_vs_u0.png)

### HSTRICTV3D_GPRODSEDGE_0033 — product_poly_fourier (GPROD/SEDGE)

- 선택 순위 / 선택 점수: `2` / `4.7397e+00`
- 외력 스케일 배수: `4.0000e+00`
- 외력 RMS 크기: `1.4630e+00`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `3.6960e-01` / `1.3359e+00` / `1.6167e+00`
- 전체 구간 평균 차이 / 최대 차이: `2.7866e-02` / `1.1363e-01`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `5.2736e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(1560.75)*((sqrt(x + 0.00)*sqrt(1.00 - x + 0.00))*(0.63*(x - 0.50)**4)*(-0.51*cos(5.00*pi*x)))`

![HSTRICTV3D_GPRODSEDGE_0033](images/HSTRICTV3D_GPRODSEDGE_0033_uf_vs_u0.png)

### HSTRICTV3D_GPOLYSMIX_0077 — poly_centered (GPOLY/SMIX)

- 선택 순위 / 선택 점수: `3` / `4.5912e+00`
- 외력 스케일 배수: `8.0000e+00`
- 외력 RMS 크기: `5.9456e+00`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `3.0515e-01` / `1.6043e+00` / `1.5702e+00`
- 전체 구간 평균 차이 / 최대 차이: `5.1611e-01` / `1.3956e+00`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `4.4409e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(351.03)*((x*(1.00 - x))*(0.36*(x - 0.50) + 1.01*(x - 0.50)**2 + 0.95*(x - 0.50)**4 + 1.06*(x - 0.50)**5))`

![HSTRICTV3D_GPOLYSMIX_0077](images/HSTRICTV3D_GPOLYSMIX_0077_uf_vs_u0.png)

### HSTRICTV3D_GRATSGLOB_0075 — rational_mixture (GRAT/SGLOB)

- 선택 순위 / 선택 점수: `4` / `4.3842e+00`
- 외력 스케일 배수: `4.0000e+00`
- 외력 RMS 크기: `8.0221e+00`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `3.5769e-01` / `1.5129e+00` / `1.4704e+00`
- 전체 구간 평균 차이 / 최대 차이: `9.7751e-01` / `2.5726e+00`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `8.3267e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(4.50)*(0.78/(1.00 + 93.05*(x - 0.62)**2) + 1.29/(1.00 + 41.41*(x - 0.44)**2) + 2.16/(1.00 + 7.46*(x - 0.32)**2) - 1.20/(1.00 + 12.99*(x - 0.70)**2))`

![HSTRICTV3D_GRATSGLOB_0075](images/HSTRICTV3D_GRATSGLOB_0075_uf_vs_u0.png)

### HSTRICTV3D_GMSCLSLOC_0198 — multiscale_hybrid (GMSCL/SLOC)

- 선택 순위 / 선택 점수: `5` / `4.3534e+00`
- 외력 스케일 배수: `8.0000e+00`
- 외력 RMS 크기: `1.0156e+01`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `5.0200e-01` / `1.4659e+00` / `1.4548e+00`
- 전체 구간 평균 차이 / 최대 차이: `4.7180e-01` / `1.2584e+00`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `5.8287e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(23.62)*((0.33*sin(2.00*pi*x)) + (-1.25/(1.00 + 52.87*(x - 0.06)**2)*cos(10.00*pi*x)))`

![HSTRICTV3D_GMSCLSLOC_0198](images/HSTRICTV3D_GMSCLSLOC_0198_uf_vs_u0.png)

### HSTRICTV3D_GBNDSEDGE_0288 — boundary_layer (GBND/SEDGE)

- 선택 순위 / 선택 점수: `6` / `4.2904e+00`
- 외력 스케일 배수: `1.6000e+01`
- 외력 RMS 크기: `1.2951e+01`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `5.2995e-01` / `1.4670e+00` / `1.4446e+00`
- 전체 구간 평균 차이 / 최대 차이: `5.9096e-01` / `2.0442e+00`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `2.7756e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(36.75)*(2.08*exp(-((1.00 - x)/0.05)**2)*cos(2.00*pi*x))`

![HSTRICTV3D_GBNDSEDGE_0288](images/HSTRICTV3D_GBNDSEDGE_0288_uf_vs_u0.png)

### HSTRICTV3D_GCOMPSMIX_0084 — nested_trig_modulation (GCOMP/SMIX)

- 선택 순위 / 선택 점수: `7` / `4.2660e+00`
- 외력 스케일 배수: `8.0000e+00`
- 외력 RMS 크기: `1.3898e+01`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `3.3734e-01` / `1.3631e+00` / `1.4540e+00`
- 전체 구간 평균 차이 / 최대 차이: `4.8805e-01` / `1.4940e+00`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `5.5511e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(9.98)*((-1.92*sin(6.00*pi*x + 0.31*cos(5.00*pi*x))) + 0.53*(x - 0.50)**2)`

![HSTRICTV3D_GCOMPSMIX_0084](images/HSTRICTV3D_GCOMPSMIX_0084_uf_vs_u0.png)

### HSTRICTV3D_GSTEPSMIX_0071 — smooth_step_combo (GSTEP/SMIX)

- 선택 순위 / 선택 점수: `8` / `4.2640e+00`
- 외력 스케일 배수: `4.0000e+00`
- 외력 RMS 크기: `9.5380e+00`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `3.0556e-01` / `1.4824e+00` / `1.4382e+00`
- 전체 구간 평균 차이 / 최대 차이: `9.5296e-01` / `2.2878e+00`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `5.5511e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(19.31)*(-1.15*(1.00/(1.00 + exp(-44.77*(x - 0.52)))) + 0.51*(1.00/(1.00 + exp(-38.42*(x - 0.61)))))`

![HSTRICTV3D_GSTEPSMIX_0071](images/HSTRICTV3D_GSTEPSMIX_0071_uf_vs_u0.png)

### HSTRICTV3D_GGAUSSLOC_0250 — gaussian_mixture (GGAUS/SLOC)

- 선택 순위 / 선택 점수: `9` / `4.1735e+00`
- 외력 스케일 배수: `1.6000e+01`
- 외력 RMS 크기: `2.2398e+01`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `3.3273e-01` / `1.4269e+00` / `1.4052e+00`
- 전체 구간 평균 차이 / 최대 차이: `1.7836e+00` / `5.2581e+00`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `2.2204e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(47.33)*(-1.24*exp(-((x - 0.90)/0.12)**2))`

![HSTRICTV3D_GGAUSSLOC_0250](images/HSTRICTV3D_GGAUSSLOC_0250_uf_vs_u0.png)

### HSTRICTV3D_GMSCLSOSC_0162 — multiscale_hybrid (GMSCL/SOSC)

- 선택 순위 / 선택 점수: `10` / `4.1542e+00`
- 외력 스케일 배수: `8.0000e+00`
- 외력 RMS 크기: `5.7929e+00`
- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `4.1724e-01` / `1.4026e+00` / `1.3871e+00`
- 전체 구간 평균 차이 / 최대 차이: `6.6554e-01` / `1.8534e+00`
- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `4.9960e-16`
- 실제 사용한 `f(x)` 식(표시용 반올림): `(5.16)*((1.11*sin(1.00*pi*x) + 0.55*sin(2.00*pi*x) + 0.90*sin(3.00*pi*x)) + (-0.91/(1.00 + 90.52*(x - 0.56)**2)*cos(16.00*pi*x)))`

![HSTRICTV3D_GMSCLSOSC_0162](images/HSTRICTV3D_GMSCLSOSC_0162_uf_vs_u0.png)

## 생성 파일

- `heat_counterfactual_visual_compare_rows.csv`: 케이스별 수치값 표입니다.
- `heat_counterfactual_visual_compare_rows.json`: 같은 내용과 수식을 JSON으로 저장한 파일입니다.
- `images/*.png`: 케이스별 비교 그림입니다.
- `004_HEAT_COUNTERFACTUAL_VISUAL_COMPARE.pdf`: 이 보고서를 PDF로 묶은 파일입니다.
