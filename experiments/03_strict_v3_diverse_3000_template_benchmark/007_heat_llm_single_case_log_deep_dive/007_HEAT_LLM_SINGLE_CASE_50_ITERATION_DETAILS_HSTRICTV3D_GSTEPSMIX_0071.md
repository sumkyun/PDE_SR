# 007-DETAIL 50회 LLM 시행 로그 전체 분석 — HSTRICTV3D_GSTEPSMIX_0071

이 파일은 요약이 아니라, 50번의 LLM iterative-SR 시행 로그를 iteration 단위로 전부 펼친 분석입니다.
각 시행마다 prompt에 들어간 직전 MSE, raw response 유효 후보 수, validation 오류, 평가된 후보별 MSE/NMSE/corr, 선택된 수식을 함께 기록했습니다.

## 읽는 법

- `prompt prev MSE`: 해당 iteration prompt에 feedback으로 들어간 직전 선택 후보의 MSE입니다. iteration 1은 이전 후보가 없어서 `n/a`입니다.
- `current min MSE`: 그 iteration에서 평가된 후보들 중 가장 낮은 `x0_t` score입니다.
- `best-so-far MSE`: 1회부터 현재까지의 전역 최저 MSE입니다.
- `Δ prev iter`: 직전 iteration 선택 후보 대비 MSE 변화입니다. 음수면 직전 시행보다 좋아진 것입니다.
- `Δ prev best`: 직전 전역 best 대비 MSE 변화입니다. 음수면 전역 best 갱신입니다.
- `f NMSE/corr`: 정답 f 식과 후보 f 식을 같은 x grid에서 직접 비교한 값입니다. forward PDE의 u-NMSE가 아닙니다.
- 함수식 내부 숫자는 사람이 읽기 쉽도록 소수 둘째 자리까지 표시했습니다.

## 전체 로그 수량 체크

- raw response 로그: `50`개
- iteration JSON 로그: `50`개
- 의도한 후보 slot: `150`개 (= 50회 × 3개)
- 실제 평가된 후보: `134`개
- 줄어든 후보 slot: `16`개
- valid pair count 분포: `{1: 7, 2: 2, 3: 41}`
- parse 실패: `0`개
- validation 실패가 있었던 raw response: `2`개
- feedback MSE 불일치: `0`개

핵심: 로그는 50회 전부 남아 있고 feedback 숫자는 맞았습니다. 문제는 50회 중 44회가 전역 best를 못 갱신했고, 9회는 평가 가능한 후보가 3개보다 적었으며, 탐색이 정답의 두 logistic step 대신 round-number tanh/rational/trig surrogate로 흘렀다는 점입니다.

## 50회 한 줄 요약

| iter | label | raw valid/eval | prompt prev MSE | current min MSE | best-so-far MSE | Δ prev iter | Δ prev best | selected | f NMSE | f corr |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `global_best_update` | 3/3 | n/a | 1.6557e+01 | 1.6557e+01 | n/a | n/a | 2 | 3.7336e-01 | 7.9373e-01 |
| 2 | `global_best_update` | 3/3 | 1.6557e+01 | 3.6117e+00 | 3.6117e+00 | -1.2945e+01 | -1.2945e+01 | 3 | 8.3286e-02 | 9.5978e-01 |
| 3 | `no_improvement` | 3/3 | 3.6117e+00 | 5.7859e+00 | 3.6117e+00 | +2.1741e+00 | +2.1741e+00 | 3 | 1.2881e-01 | 9.3365e-01 |
| 4 | `no_improvement` | 3/3 | 5.7859e+00 | 1.4804e+01 | 3.6117e+00 | +9.0183e+00 | +1.1192e+01 | 2 | 3.3755e-01 | 8.7526e-01 |
| 5 | `no_improvement` | 3/3 | 1.4804e+01 | 2.1897e+01 | 3.6117e+00 | +7.0932e+00 | +1.8286e+01 | 3 | 4.9432e-01 | 7.9162e-01 |
| 6 | `no_improvement,underfilled_candidates` | 1/1 | 2.1897e+01 | 2.4833e+01 | 3.6117e+00 | +2.9355e+00 | +2.1221e+01 | 1 | 5.5529e-01 | 8.6963e-01 |
| 7 | `global_best_update` | 3/3 | 2.4833e+01 | 3.5852e+00 | 3.5852e+00 | -2.1248e+01 | -2.6500e-02 | 3 | 8.1863e-02 | 9.5821e-01 |
| 8 | `no_improvement` | 3/3 | 3.5852e+00 | 1.4742e+01 | 3.5852e+00 | +1.1157e+01 | +1.1157e+01 | 2 | 3.2635e-01 | 8.2644e-01 |
| 9 | `local_improvement_only` | 3/3 | 1.4742e+01 | 9.9508e+00 | 3.5852e+00 | -4.7913e+00 | +6.3656e+00 | 2 | 2.2318e-01 | 8.8365e-01 |
| 10 | `no_improvement` | 3/3 | 9.9508e+00 | 1.8022e+01 | 3.5852e+00 | +8.0712e+00 | +1.4437e+01 | 2 | 3.9872e-01 | 7.9753e-01 |
| 11 | `local_improvement_only,underfilled_candidates` | 1/1 | 1.8022e+01 | 1.7560e+01 | 3.5852e+00 | -4.6163e-01 | +1.3975e+01 | 1 | 3.8853e-01 | 7.8262e-01 |
| 12 | `no_improvement` | 3/3 | 1.7560e+01 | 1.8142e+01 | 3.5852e+00 | +5.8197e-01 | +1.4557e+01 | 1 | 4.0266e-01 | 7.7332e-01 |
| 13 | `no_improvement` | 3/3 | 1.8142e+01 | 1.9137e+01 | 3.5852e+00 | +9.9485e-01 | +1.5552e+01 | 1 | 4.2607e-01 | 7.5770e-01 |
| 14 | `local_improvement_only` | 3/3 | 1.9137e+01 | 1.4555e+01 | 3.5852e+00 | -4.5823e+00 | +1.0970e+01 | 3 | 3.2980e-01 | 8.5672e-01 |
| 15 | `local_improvement_only` | 3/3 | 1.4555e+01 | 1.1455e+01 | 3.5852e+00 | -3.0994e+00 | +7.8703e+00 | 2 | 2.5221e-01 | 8.7480e-01 |
| 16 | `no_improvement` | 3/3 | 1.1455e+01 | 1.4593e+01 | 3.5852e+00 | +3.1377e+00 | +1.1008e+01 | 3 | 3.2259e-01 | 8.5710e-01 |
| 17 | `no_improvement` | 3/3 | 1.4593e+01 | 1.6140e+01 | 3.5852e+00 | +1.5466e+00 | +1.2555e+01 | 3 | 3.6192e-01 | 7.9891e-01 |
| 18 | `local_improvement_only` | 3/3 | 1.6140e+01 | 1.4879e+01 | 3.5852e+00 | -1.2606e+00 | +1.1294e+01 | 2 | 3.2834e-01 | 8.6056e-01 |
| 19 | `local_improvement_only` | 3/3 | 1.4879e+01 | 3.6739e+00 | 3.5852e+00 | -1.1205e+01 | +8.8656e-02 | 2 | 8.1324e-02 | 9.5862e-01 |
| 20 | `global_best_update` | 3/3 | 3.6739e+00 | 3.2533e+00 | 3.2533e+00 | -4.2062e-01 | -3.3197e-01 | 3 | 7.1634e-02 | 9.6405e-01 |
| 21 | `global_best_update` | 3/3 | 3.2533e+00 | 2.7767e+00 | 2.7767e+00 | -4.7662e-01 | -4.7662e-01 | 1 | 6.0963e-02 | 9.6912e-01 |
| 22 | `no_improvement` | 3/3 | 2.7767e+00 | 2.5156e+01 | 2.7767e+00 | +2.2379e+01 | +2.2379e+01 | 1 | 5.6256e-01 | 7.8134e-01 |
| 23 | `local_improvement_only` | 3/3 | 2.5156e+01 | 4.3607e+00 | 2.7767e+00 | -2.0795e+01 | +1.5840e+00 | 1 | 9.6321e-02 | 9.5530e-01 |
| 24 | `no_improvement,underfilled_candidates` | 1/1 | 4.3607e+00 | 2.5876e+01 | 2.7767e+00 | +2.1515e+01 | +2.3099e+01 | 1 | 5.7773e-01 | 8.3597e-01 |
| 25 | `local_improvement_only` | 3/3 | 2.5876e+01 | 5.9411e+00 | 2.7767e+00 | -1.9935e+01 | +3.1645e+00 | 3 | 1.3820e-01 | 9.3562e-01 |
| 26 | `local_improvement_only` | 3/3 | 5.9411e+00 | 4.3899e+00 | 2.7767e+00 | -1.5512e+00 | +1.6132e+00 | 2 | 9.7504e-02 | 9.5313e-01 |
| 27 | `no_improvement` | 3/3 | 4.3899e+00 | 5.3838e+00 | 2.7767e+00 | +9.9386e-01 | +2.6071e+00 | 2 | 1.2167e-01 | 9.3720e-01 |
| 28 | `no_improvement,exact_repeat,underfilled_candidates` | 1/1 | 5.3838e+00 | 5.3838e+00 | 2.7767e+00 | +0.0000e+00 | +2.6071e+00 | 1 | 1.2167e-01 | 9.3720e-01 |
| 29 | `no_improvement,exact_repeat` | 3/3 | 5.3838e+00 | 5.3838e+00 | 2.7767e+00 | +0.0000e+00 | +2.6071e+00 | 1 | 1.2167e-01 | 9.3720e-01 |
| 30 | `no_improvement` | 3/3 | 5.3838e+00 | 5.3838e+00 | 2.7767e+00 | -4.4409e-15 | +2.6071e+00 | 1 | 1.2167e-01 | 9.3720e-01 |
| 31 | `no_improvement` | 3/3 | 5.3838e+00 | 8.4778e+00 | 2.7767e+00 | +3.0940e+00 | +5.7011e+00 | 2 | 1.8972e-01 | 9.0150e-01 |
| 32 | `no_improvement` | 3/3 | 8.4778e+00 | 1.2492e+01 | 2.7767e+00 | +4.0145e+00 | +9.7156e+00 | 3 | 2.7846e-01 | 8.5065e-01 |
| 33 | `no_improvement` | 3/3 | 1.2492e+01 | 1.4793e+01 | 2.7767e+00 | +2.3004e+00 | +1.2016e+01 | 1 | 3.2769e-01 | 8.2491e-01 |
| 34 | `local_improvement_only` | 3/3 | 1.4793e+01 | 4.3304e+00 | 2.7767e+00 | -1.0462e+01 | +1.5537e+00 | 1 | 1.0412e-01 | 9.5196e-01 |
| 35 | `no_improvement` | 3/3 | 4.3304e+00 | 4.3304e+00 | 2.7767e+00 | +8.8818e-16 | +1.5537e+00 | 1 | 1.0412e-01 | 9.5196e-01 |
| 36 | `no_improvement` | 3/3 | 4.3304e+00 | 7.6623e+00 | 2.7767e+00 | +3.3319e+00 | +4.8856e+00 | 3 | 1.7109e-01 | 9.2492e-01 |
| 37 | `no_improvement` | 3/3 | 7.6623e+00 | 9.1218e+00 | 2.7767e+00 | +1.4596e+00 | +6.3452e+00 | 1 | 2.0419e-01 | 9.1543e-01 |
| 38 | `no_improvement,exact_repeat,underfilled_candidates` | 1/1 | 9.1218e+00 | 9.1218e+00 | 2.7767e+00 | +0.0000e+00 | +6.3452e+00 | 1 | 2.0419e-01 | 9.1543e-01 |
| 39 | `no_improvement,underfilled_candidates,validation_error` | 2/2 | 9.1218e+00 | 9.1218e+00 | 2.7767e+00 | +0.0000e+00 | +6.3452e+00 | 1 | 2.0419e-01 | 9.1543e-01 |
| 40 | `no_improvement` | 3/3 | 9.1218e+00 | 1.5625e+01 | 2.7767e+00 | +6.5034e+00 | +1.2849e+01 | 2 | 3.5063e-01 | 8.0962e-01 |
| 41 | `local_improvement_only` | 3/3 | 1.5625e+01 | 1.4100e+01 | 2.7767e+00 | -1.5250e+00 | +1.1324e+01 | 3 | 3.1119e-01 | 8.3125e-01 |
| 42 | `no_improvement,underfilled_candidates,validation_error` | 2/2 | 1.4100e+01 | 1.6765e+01 | 2.7767e+00 | +2.6652e+00 | +1.3989e+01 | 1 | 3.7221e-01 | 7.9813e-01 |
| 43 | `local_improvement_only` | 3/3 | 1.6765e+01 | 7.5697e+00 | 2.7767e+00 | -9.1958e+00 | +4.7930e+00 | 2 | 1.7555e-01 | 9.3026e-01 |
| 44 | `no_improvement` | 3/3 | 7.5697e+00 | 1.4621e+01 | 2.7767e+00 | +7.0509e+00 | +1.1844e+01 | 1 | 3.2641e-01 | 8.6432e-01 |
| 45 | `no_improvement` | 3/3 | 1.4621e+01 | 1.4621e+01 | 2.7767e+00 | +0.0000e+00 | +1.1844e+01 | 1 | 3.2641e-01 | 8.6432e-01 |
| 46 | `no_improvement,underfilled_candidates` | 1/1 | 1.4621e+01 | 5.8455e+01 | 2.7767e+00 | +4.3835e+01 | +5.5678e+01 | 1 | 1.2994e+00 | 9.5749e-02 |
| 47 | `local_improvement_only` | 3/3 | 5.8455e+01 | 3.2946e+01 | 2.7767e+00 | -2.5510e+01 | +3.0169e+01 | 3 | 7.2603e-01 | 7.5281e-01 |
| 48 | `local_improvement_only` | 3/3 | 3.2946e+01 | 1.5078e+01 | 2.7767e+00 | -1.7867e+01 | +1.2302e+01 | 2 | 3.3738e-01 | 8.1499e-01 |
| 49 | `global_best_update` | 3/3 | 1.5078e+01 | 1.6771e+00 | 1.6771e+00 | -1.3401e+01 | -1.0996e+00 | 1 | 3.7279e-02 | 9.8124e-01 |
| 50 | `no_improvement,exact_repeat,underfilled_candidates` | 1/1 | 1.6771e+00 | 1.6771e+00 | 1.6771e+00 | +0.0000e+00 | +0.0000e+00 | 1 | 3.7279e-02 | 9.8124e-01 |

## Iteration별 후보 상세

### Iteration 01 — `global_best_update`

- feedback: prompt prev MSE `n/a`, 직전 선택 MSE `n/a`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `1.6557e+01`, best-so-far `1.6557e+01`
- selected f 직접 비교: MSE `1.6820e+01`, NMSE `3.7336e-01`, corr `7.9373e-01`
- note: 이 시행에서 전역 best가 갱신됨. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 3.2131e+01 | +1.5574e+01 | n/a | 7.1733e-01 | 8.7363e-01 | gaussian/exp,tanh/step | `((-9.48)*(tanh(20.00*(x - 0.50)))) + ((-13.26)*(exp(-((x - 0.30)/0.10)**2)))` | smooth step and localized bump combination |
| 2 | Y | 1.6557e+01 | +0.0000e+00 | n/a | 3.7336e-01 | 7.9373e-01 | rational,trig | `((0.06)*(sin(3.00*pi*x))) + ((-18.41)*(1.00/(1.00 + 50.00*(x - 0.70)**2)))` | Fourier and rational bump combination |
| 3 |  | 1.7439e+01 | +8.8217e-01 | n/a | 3.8720e-01 | 7.8643e-01 | polynomial,tanh/step | `((-1.61)*(tanh(15.00*(x - 0.20)))) + ((-16.55)*(x**2))` | smooth step and polynomial combination |

### Iteration 02 — `global_best_update`

- feedback: prompt prev MSE `1.6557e+01`, 직전 선택 MSE `1.6557e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `3.6117e+00`, best-so-far `3.6117e+00`
- selected f 직접 비교: MSE `3.7521e+00`, NMSE `8.3286e-02`, corr `9.5978e-01`
- note: 이 시행에서 전역 best가 갱신됨.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 2.5508e+01 | +2.1897e+01 | +8.9518e+00 | 5.6934e-01 | 8.0707e-01 | gaussian/exp,tanh/step,trig | `((-6.69)*(tanh(50.00*(x - 0.30)))) + ((-7.70)*(exp(-((x - 0.70)/0.10)**2))) + ((-3.57)*(sin(4.00*pi*x)))` | Combination of smooth step, Gaussian bump, and a higher frequency sin for diverse shape coverage. |
| 2 |  | 3.5285e+01 | +3.1673e+01 | +1.8728e+01 | 7.7799e-01 | 6.1927e-01 | rational,tanh/step,trig | `((-17.42)*(1.00/(1.00 + 50.00*(x - 0.40)**2))) + ((-8.35)*(tanh(30.00*(x - 0.60)))) + ((-1.41)*(cos(2.00*pi*x)))` | Rational bump, smooth step, and a mid-frequency cosine to explore different spatial behaviors. |
| 3 | Y | 3.6117e+00 | +0.0000e+00 | -1.2945e+01 | 8.3286e-02 | 9.5978e-01 | gaussian/exp,polynomial,tanh/step,trig | `((-6.32)*(tanh(60.00*(x - 0.50)))) + ((-3.35)*(exp(-((x - 0.20)/0.15)**2))) + ((-6.59)*(sin(pi*x))) + ((-5.59)*(x**3))` | A sharp tanh, a broader Gaussian, a fundamental sine, and a cubic polynomial for varied spatial profiles. |

### Iteration 03 — `no_improvement`

- feedback: prompt prev MSE `3.6117e+00`, 직전 선택 MSE `3.6117e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `5.7859e+00`, best-so-far `3.6117e+00`
- selected f 직접 비교: MSE `5.8031e+00`, NMSE `1.2881e-01`, corr `9.3365e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 2.2186e+01 | +1.6401e+01 | +1.8575e+01 | 4.9540e-01 | 8.6075e-01 | gaussian/exp,tanh/step,trig | `((-10.71)*(tanh(60.00*(x - 0.50)))) + ((-15.12)*(exp(-((x - 0.20)/0.15)**2))) + ((1.15)*(sin(4.00*pi*x)))` | Combining a smooth step, a localized Gaussian bump, and a higher-frequency sine wave to capture diverse spatial features. |
| 2 |  | 1.8147e+01 | +1.2361e+01 | +1.4535e+01 | 4.0022e-01 | 7.8110e-01 | polynomial,tanh/step,trig | `((-5.97)*(sin(pi*x))) + ((-1.02)*(tanh(40.00*(x - 0.70)))) + ((-15.11)*(x**3))` | Mixing a global sine wave with a localized step and a polynomial term for diverse spatial forcing. |
| 3 | Y | 5.7859e+00 | +0.0000e+00 | +2.1741e+00 | 1.2881e-01 | 9.3365e-01 | gaussian/exp,tanh/step,trig | `((-5.12)*(exp(-((x - 0.50)/0.20)**2))) + ((6.80)*(sin(2.00*pi*x))) + ((2.71)*(tanh(80.00*(x - 0.30)))) + ((-12.26)*(x))` | Combining a broader Gaussian, a different frequency sine, a steeper tanh, and a linear term for shape diversity. |

### Iteration 04 — `no_improvement`

- feedback: prompt prev MSE `5.7859e+00`, 직전 선택 MSE `5.7859e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `1.4804e+01`, best-so-far `3.6117e+00`
- selected f 직접 비교: MSE `1.5207e+01`, NMSE `3.3755e-01`, corr `8.7526e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 4.3069e+01 | +2.8264e+01 | +3.7283e+01 | 9.5491e-01 | 6.6492e-01 | gaussian/exp,tanh/step,trig | `((-1.10)*(exp(-((x - 0.50)/0.10)**2))) + ((-0.11)*(sin(10.00*pi*x))) + ((-6.87)*(tanh(50.00*(x - 0.30))))` | Mix of localized bump, high-frequency Fourier, and smooth step to capture diverse spatial features. |
| 2 | Y | 1.4804e+01 | +0.0000e+00 | +9.0183e+00 | 3.3755e-01 | 8.7526e-01 | polynomial,tanh/step,trig | `((-2.14)*(tanh(80.00*(x - 0.50)))) + ((-3.95)*(sin(4.00*pi*x))) + ((-20.31)*(x**3))` | Combination of smooth step, medium-frequency Fourier, and a cubic polynomial for varied spatial behavior. |
| 3 |  | 2.3625e+01 | +8.8203e+00 | +1.7839e+01 | 5.3573e-01 | 7.3934e-01 | gaussian/exp,rational,trig | `((0.76)*(exp(-((x - 0.20)/0.30)**2))) + ((-21.05)*(1.00/(1.00 + 100.00*(x - 0.70)**2))) + ((1.51)*(cos(6.00*pi*x)))` | Includes two distinct localized shapes (Gaussian and rational) along with a cosine term for spatial complexity. |

### Iteration 05 — `no_improvement`

- feedback: prompt prev MSE `1.4804e+01`, 직전 선택 MSE `1.4804e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `2.1897e+01`, best-so-far `3.6117e+00`
- selected f 직접 비교: MSE `2.2270e+01`, NMSE `4.9432e-01`, corr `7.9162e-01`
- note: 직전/전역 best 대비 개선 없음. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 2.6113e+01 | +4.2155e+00 | +1.1309e+01 | 5.7814e-01 | 8.4293e-01 | tanh/step,trig | `((-6.98)*(tanh(50.00*(x - 0.50)))) + ((-0.41)*(sin(2.00*pi*x))) + ((-42.56)*((x - 0.50)**2))` | mixed candidate with smooth step, oscillation, and localized bump |
| 2 |  | 8.9014e+01 | +6.7117e+01 | +7.4210e+01 | 1.9720e+00 | -5.5970e-03 | tanh/step,trig | `((-0.24)*(tanh(100.00*(x - 0.70)))) + ((-1.85)*(sin(3.00*pi*x)))` | candidate with a sharp step and higher frequency oscillation |
| 3 | Y | 2.1897e+01 | +0.0000e+00 | +7.0932e+00 | 4.9432e-01 | 7.9162e-01 | gaussian/exp,polynomial,trig | `((2.63)*(exp(-((x - 0.30)/0.10)**2))) + ((5.84)*(cos(2.00*pi*x))) + ((-27.15)*(x**4))` | localized candidate with Gaussian bump, polynomial, and global cosine |

### Iteration 06 — `no_improvement,underfilled_candidates`

- feedback: prompt prev MSE `2.1897e+01`, 직전 선택 MSE `2.1897e+01`
- raw/eval: parse_ok `True`, valid_pair_count `1`, raw candidates `1`, evaluated `1`
- selected: candidate `1`, current min MSE `2.4833e+01`, best-so-far `3.6117e+00`
- selected f 직접 비교: MSE `2.5016e+01`, NMSE `5.5529e-01`, corr `8.6963e-01`
- note: 직전/전역 best 대비 개선 없음. 요청한 3개 중 평가 가능한 후보가 1개뿐이라 탐색 예산이 줄어듦.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 2.4833e+01 | +0.0000e+00 | +2.9355e+00 | 5.5529e-01 | 8.6963e-01 | gaussian/exp,tanh/step,trig | `((-18.91)*(exp(-((x - 0.30)/0.10)**2))) + ((-5.55)*(cos(3.00*pi*x))) + ((-9.88)*(tanh(10.00*(x - 0.50))))` | This candidate combines a localized Gaussian, a higher-frequency cosine, and a smooth step, aiming for shape diversity across localized and global features. It moves away from poly |

### Iteration 07 — `global_best_update`

- feedback: prompt prev MSE `2.4833e+01`, 직전 선택 MSE `2.4833e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `3.5852e+00`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `3.6880e+00`, NMSE `8.1863e-02`, corr `9.5821e-01`
- note: 이 시행에서 전역 best가 갱신됨.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 2.8623e+01 | +2.5038e+01 | +3.7899e+00 | 6.2943e-01 | 8.7138e-01 | gaussian/exp,tanh/step,trig | `((-16.14)*(exp(-((x - 0.50)/0.10)**2))) + ((-6.89)*(tanh(20.00*(x - 0.50)))) + ((-4.21)*(cos(2.00*pi*x)))` | Combination of a localized Gaussian bump, a smooth step, and a global cosine wave to capture diverse spatial features. |
| 2 |  | 3.3302e+01 | +2.9716e+01 | +8.4687e+00 | 7.4066e-01 | 5.9206e-01 | gaussian/exp,tanh/step,trig | `((-7.53)*(tanh(15.00*(x - 0.20)))) + ((-4.13)*(exp(-((x - 0.80)/0.05)**2))) + ((-2.13)*(sin(3.00*pi*x)))` | Incorporates a shifted tanh step, a narrow Gaussian, and a higher frequency sine wave for varied spatial behavior. |
| 3 | Y | 3.5852e+00 | +0.0000e+00 | -2.1248e+01 | 8.1863e-02 | 9.5821e-01 | gaussian/exp,polynomial,tanh/step,trig | `((10.70)*(x**2)) + ((-22.11)*(exp(-((x - 0.10)/0.20)**2))) + ((10.90)*(tanh(10.00*(x - 0.70)))) + ((33.31)*(cos(pi*x)))` | A mix of polynomial, Gaussian bump, smooth step, and a low-frequency cosine to cover a range of spatial characteristics. |

### Iteration 08 — `no_improvement`

- feedback: prompt prev MSE `3.5852e+00`, 직전 선택 MSE `3.5852e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `1.4742e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.4702e+01`, NMSE `3.2635e-01`, corr `8.2644e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 3.7243e+01 | +2.2501e+01 | +3.3658e+01 | 8.2714e-01 | 6.6230e-01 | gaussian/exp,tanh/step,trig | `((-18.37)*(exp(-((x - 0.50) / 0.20)**2))) + ((-6.72)*(tanh(20.00 * (x - 0.70)))) + ((0.64)*(cos(9.00 * pi * x)))` | Combination of localized Gaussian, smooth step, and higher frequency Fourier term to capture diverse shapes and address non-local effects. |
| 2 | Y | 1.4742e+01 | +0.0000e+00 | +1.1157e+01 | 3.2635e-01 | 8.2644e-01 | polynomial,tanh/step,trig | `((-17.13)*(x**3)) + ((-2.91)*(tanh(15.00 * (x - 0.30)) - tanh(15.00 * (x - 0.80)))) + ((0.17)*(sin(7.00 * pi * x)))` | Utilizing a polynomial, a difference of tanh functions for sharper localization, and a Fourier term. |
| 3 |  | 2.3728e+01 | +8.9860e+00 | +2.0143e+01 | 5.2103e-01 | 6.9306e-01 | gaussian/exp,tanh/step,trig | `((12.17)*(1.00 / (1.00 + 100.00 * (x - 0.40)**2))) + ((-10.98)*(exp(-((x - 0.20) / 0.10)**2) * cos(4.00 * pi * x))) + ((-11.61)*(tanh(25.00 * x)))` | Incorporating a rational bump, a localized Gaussian-Fourier product, and a steep tanh to explore different spatial variations. |

### Iteration 09 — `local_improvement_only`

- feedback: prompt prev MSE `1.4742e+01`, 직전 선택 MSE `1.4742e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `9.9508e+00`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.0055e+01`, NMSE `2.2318e-01`, corr `8.8365e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 1.4645e+01 | +4.6937e+00 | -9.7612e-02 | 3.2580e-01 | 8.2184e-01 | polynomial,tanh/step,trig | `((-2.60)*(tanh(20.00*(x - 0.40)) - tanh(20.00*(x - 0.60)))) + ((1.70)*(sin(5.00*pi*x))) + ((-18.39)*(x**2))` | Combination of a localized smooth step, a global sine wave, and a quadratic polynomial to capture diverse spatial features. |
| 2 | Y | 9.9508e+00 | +0.0000e+00 | -4.7913e+00 | 2.2318e-01 | 8.8365e-01 | gaussian/exp,polynomial,trig | `((-6.78)*(exp(-((x - 0.50)/0.10)**2))) + ((-4.76)*(cos(3.00*pi*x))) + ((-21.22)*(x**3))` | A localized Gaussian bump combined with a cosine wave and a cubic polynomial addresses diversity by introducing sharp localized features and different global modes. |
| 3 |  | 2.0415e+01 | +1.0465e+01 | +5.6732e+00 | 4.5690e-01 | 8.4350e-01 | rational,tanh/step,trig | `((-4.76)*(1.00/(1.00 + 100.00*(x - 0.50)**2))) + ((6.01)*(sin(2.00*pi*x))) + ((-5.21)*(tanh(10.00*(x - 0.20))))` | A mix of a localized rational bump, a lower frequency sine wave, and a shifted smooth step to explore a different set of spatial variations. |

### Iteration 10 — `no_improvement`

- feedback: prompt prev MSE `9.9508e+00`, 직전 선택 MSE `9.9508e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `1.8022e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.7963e+01`, NMSE `3.9872e-01`, corr `7.9753e-01`
- note: 직전/전역 best 대비 개선 없음. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 3.7845e+01 | +1.9823e+01 | +2.7894e+01 | 8.4450e-01 | 6.5300e-01 | gaussian/exp,tanh/step,trig | `((-3.30)*(exp(-((x - 0.50)/0.20)**2))) + ((1.31)*(cos(4.00*pi*x))) + ((-6.57)*(tanh(20.00*(x - 0.30))))` | Mix of localized Gaussian, higher frequency Fourier, and smooth step functions to capture diverse spatial features. |
| 2 | Y | 1.8022e+01 | +0.0000e+00 | +8.0712e+00 | 3.9872e-01 | 7.9753e-01 | polynomial,rational | `((-5.25)*(1.00/(1.00 + 5.00*(x - 0.60)**2))) + ((-14.15)*(x**3))` | Combination of a localized rational bump and a global polynomial term. |
| 3 |  | 8.6285e+01 | +6.8263e+01 | +7.6334e+01 | 1.9145e+00 | 9.3269e-04 | gaussian/exp,tanh/step,trig | `((-9.23)*(exp(-((x - 0.70)/0.15)**2) * sin(3.00*pi*x))) + ((0.54)*(tanh(15.00*(x - 0.70))))` | Localized modulated oscillation combined with a smooth step, offering a more complex interaction of shapes. |

### Iteration 11 — `local_improvement_only,underfilled_candidates`

- feedback: prompt prev MSE `1.8022e+01`, 직전 선택 MSE `1.8022e+01`
- raw/eval: parse_ok `True`, valid_pair_count `1`, raw candidates `1`, evaluated `1`
- selected: candidate `1`, current min MSE `1.7560e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.7504e+01`, NMSE `3.8853e-01`, corr `7.8262e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함. 요청한 3개 중 평가 가능한 후보가 1개뿐이라 탐색 예산이 줄어듦. step 정답을 직접 맞추기보다 tanh+rational surrogate로 보정하는 경향.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 1.7560e+01 | +0.0000e+00 | -4.6163e-01 | 3.8853e-01 | 7.8262e-01 | polynomial,rational,tanh/step | `((-8.86)*(1.00/(1.00 + 30.00*(x - 0.50)**2))) + ((-1.68)*(tanh(20.00*(x - 0.70)))) + ((-14.62)*(x**3))` | Diverse shapes including a localized rational bump, a localized tanh step, and a global polynomial, aiming to capture different spatial characteristics of the forcing term. |

### Iteration 12 — `no_improvement`

- feedback: prompt prev MSE `1.7560e+01`, 직전 선택 MSE `1.7560e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `1.8142e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.8140e+01`, NMSE `4.0266e-01`, corr `7.7332e-01`
- note: 직전/전역 best 대비 개선 없음. step 정답을 직접 맞추기보다 tanh+rational surrogate로 보정하는 경향.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 1.8142e+01 | +0.0000e+00 | +5.8197e-01 | 4.0266e-01 | 7.7332e-01 | polynomial,rational,tanh/step | `((-7.85)*(1.00/(1.00 + 50.00*(x - 0.50)**2))) + ((-0.65)*(tanh(30.00*(x - 0.70)))) + ((-17.19)*(x**3))` | Mixed shape candidate with rational bump, tanh step, and polynomial terms. |
| 2 |  | 3.3150e+01 | +1.5008e+01 | +1.5590e+01 | 7.3686e-01 | 5.3972e-01 | gaussian/exp,tanh/step,trig | `((-6.91)*(exp(-((x - 0.50)/0.10)**2))) + ((-4.68)*(sin(3.00*pi*x))) + ((-6.47)*(tanh(20.00*(x - 0.20))))` | Candidate with a localized Gaussian, a higher frequency sine, and a localized tanh. |
| 3 |  | 8.1520e+01 | +6.3378e+01 | +6.3960e+01 | 1.8043e+00 | -6.1763e-01 | rational,tanh/step,trig | `((-7.02)*(1.00/(1.00 + 20.00*(x - 0.30)**2))) + ((-1.58)*(tanh(25.00*(x - 0.80)))) + ((0.85)*(cos(2.00*pi*x)))` | Candidate combining rational bump, tanh step, and a Fourier cosine term. |

### Iteration 13 — `no_improvement`

- feedback: prompt prev MSE `1.8142e+01`, 직전 선택 MSE `1.8142e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `1.9137e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.9195e+01`, NMSE `4.2607e-01`, corr `7.5770e-01`
- note: 직전/전역 best 대비 개선 없음. step 정답을 직접 맞추기보다 tanh+rational surrogate로 보정하는 경향.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 1.9137e+01 | +0.0000e+00 | +9.9485e-01 | 4.2607e-01 | 7.5770e-01 | polynomial,rational,tanh/step | `((-6.98)*(1.00/(1.00 + 100.00*(x - 0.50)**2))) + ((0.22)*(tanh(20.00*(x - 0.70)))) + ((-19.35)*(x**3))` | mix of localized and global shapes, inspired by previous attempt but with altered parameters and shapes |
| 2 |  | 5.5191e+01 | +3.6054e+01 | +3.7049e+01 | 1.2299e+00 | 6.3853e-01 | gaussian/exp,tanh/step,trig | `((-16.59)*(exp(-((x - 0.30)/0.10)**2))) + ((-6.68)*(tanh(15.00*(x - 0.60)))) + ((-6.56)*(cos(3.00*pi*x)))` | diverse shapes including localized, step, and Fourier |
| 3 |  | 4.2616e+01 | +2.3479e+01 | +2.4474e+01 | 9.6330e-01 | 5.7911e-01 | gaussian/exp,rational,tanh/step | `((4.41)*(1.00/(1.00 + 50.00*(x - 0.25)**2))) + ((8.82)*(tanh(25.00*(x - 0.80)))) + ((-183.71)*((x - 0.50)**3)) + ((0.01)*(exp(-100.00*(x - 0.50)**2)))` | combination of localized, step, and polynomial terms with variations from previous attempts to capture diverse effects |

### Iteration 14 — `local_improvement_only`

- feedback: prompt prev MSE `1.9137e+01`, 직전 선택 MSE `1.9137e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `1.4555e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.4858e+01`, NMSE `3.2980e-01`, corr `8.5672e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함. step 정답을 직접 맞추기보다 tanh+rational surrogate로 보정하는 경향.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 1.9137e+01 | +4.5823e+00 | +0.0000e+00 | 4.2607e-01 | 7.5770e-01 | polynomial,rational,tanh/step | `((-6.98)*(1.00/(1.00 + 100.00*(x - 0.50)**2))) + ((0.22)*(tanh(20.00*(x - 0.70)))) + ((-19.35)*(x**3))` | refined_rational_bump_step_polynomial |
| 2 |  | 6.1555e+01 | +4.7000e+01 | +4.2417e+01 | 1.3699e+00 | 3.5589e-01 | gaussian/exp,tanh/step,trig | `((6.74)*(exp(-((x - 0.30)/0.10)**2))) + ((0.10)*(sin(4.00*pi*x))) + ((-4.80)*(tanh(50.00*(x - 0.30)) - tanh(50.00*(x - 0.70))))` | gaussian_fourier_wider_step |
| 3 | Y | 1.4555e+01 | +0.0000e+00 | -4.5823e+00 | 3.2980e-01 | 8.5672e-01 | rational,tanh/step,trig | `((4.29)*(1.00/(1.00 + 200.00*(x - 0.50)**2))) + ((-10.54)*(tanh(10.00*(x - 0.20)))) + ((-6.48)*(cos(3.00*pi*x)))` | sharper_bump_shifted_step_fourier |

### Iteration 15 — `local_improvement_only`

- feedback: prompt prev MSE `1.4555e+01`, 직전 선택 MSE `1.4555e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `1.1455e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.1362e+01`, NMSE `2.5221e-01`, corr `8.7480e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 3.7416e+01 | +2.5960e+01 | +2.2861e+01 | 8.3569e-01 | 6.4904e-01 | rational,tanh/step,trig | `((-4.70)*(1.00/(1.00 + 100.00*(x - 0.50)**2))) + ((-6.53)*(tanh(20.00*(x - 0.30)))) + ((1.65)*(cos(4.00*pi*x)))` | combines a rational bump, a tanh step, and a cosine wave to capture localized and oscillatory features |
| 2 | Y | 1.1455e+01 | +0.0000e+00 | -3.0994e+00 | 2.5221e-01 | 8.7480e-01 | gaussian/exp,polynomial,trig | `((-6.76)*(exp(-((x - 0.70)/0.10)**2))) + ((1.67)*(sin(2.00*pi*x))) + ((-14.81)*(x**2))` | integrates a localized Gaussian, a sine wave, and a quadratic polynomial, offering a mix of localized and global effects |
| 3 |  | 2.8022e+01 | +1.6567e+01 | +1.3467e+01 | 6.3125e-01 | 7.3448e-01 | rational,tanh/step,trig | `((4.57)*(tanh(15.00*(x - 0.60)) - tanh(15.00*(x - 0.10)))) + ((11.91)*(cos(pi*x))) + ((0.06)*(1.00/(1.00 + 50.00*(x - 0.30)**2)))` | uses a wide smooth step, a low-frequency cosine, and another rational bump to provide diverse spatial coverage |

### Iteration 16 — `no_improvement`

- feedback: prompt prev MSE `1.1455e+01`, 직전 선택 MSE `1.1455e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `1.4593e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.4533e+01`, NMSE `3.2259e-01`, corr `8.5710e-01`
- note: 직전/전역 best 대비 개선 없음. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 4.8343e+01 | +3.3750e+01 | +3.6888e+01 | 1.0707e+00 | 9.7214e-01 | tanh/step | `((-6.89)*(tanh(20.00*(x - 0.50))))` | Local smooth step function for shape diversity and grammar. |
| 2 |  | 6.2761e+01 | +4.8168e+01 | +5.1306e+01 | 1.3963e+00 | 1.0479e-01 | gaussian/exp | `((-10.56)*(exp(-((x - 0.50)/0.20)**2)))` | Localized Gaussian bump for shape diversity and grammar. |
| 3 | Y | 1.4593e+01 | +0.0000e+00 | +3.1377e+00 | 3.2259e-01 | 8.5710e-01 | polynomial,trig | `((3.15)*(sin(2.00*pi*x))) + ((-16.64)*(x**2))` | Combination of a global Fourier term and a polynomial for shape and grammar diversity. |

### Iteration 17 — `no_improvement`

- feedback: prompt prev MSE `1.4593e+01`, 직전 선택 MSE `1.4593e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `1.6140e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.6305e+01`, NMSE `3.6192e-01`, corr `7.9891e-01`
- note: 직전/전역 best 대비 개선 없음. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 4.8251e+01 | +3.2111e+01 | +3.3658e+01 | 1.0691e+00 | 9.7295e-01 | tanh/step,trig | `((-7.73)*(tanh(20.00*(x - 0.50)))) + ((-1.21)*(sin(2.00*pi*x)))` | mixed-kernel approach combining a localized step with a global sinusoid. |
| 2 |  | 2.6880e+01 | +1.0741e+01 | +1.2287e+01 | 6.0004e-01 | 7.0756e-01 | gaussian/exp,polynomial | `((0.86)*(exp(-100.00*(x - 0.30)**2))) + ((-21.47)*(x**3))` | combining a localized Gaussian with a higher-order polynomial to capture potential localized and smoother variations. |
| 3 | Y | 1.6140e+01 | +0.0000e+00 | +1.5466e+00 | 3.6192e-01 | 7.9891e-01 | rational,trig | `((-18.93)*(1.00/(1.00 + 50.00*(x - 0.70)**2))) + ((0.99)*(cos(3.00*pi*x)))` | utilizing a rational bump for localized features and a higher-frequency cosine for global oscillations. |

### Iteration 18 — `local_improvement_only`

- feedback: prompt prev MSE `1.6140e+01`, 직전 선택 MSE `1.6140e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `1.4879e+01`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `1.4792e+01`, NMSE `3.2834e-01`, corr `8.6056e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 2.3899e+01 | +9.0195e+00 | +7.7589e+00 | 5.3717e-01 | 8.2220e-01 | rational,tanh/step,trig | `((-12.33)*(1.00/(1.00 + 500.00*(x - 0.70)**2))) + ((-6.24)*(tanh(20.00*(x - 0.30)))) + ((3.72)*(cos(5.00*pi*x)))` | combining localized rational bump and tanh step with a higher frequency cosine to capture diverse spatial features |
| 2 | Y | 1.4879e+01 | +0.0000e+00 | -1.2606e+00 | 3.2834e-01 | 8.6056e-01 | gaussian/exp,polynomial,trig | `((-7.73)*(exp(-100.00*(x - 0.50)**2))) + ((4.09)*(sin(2.00*pi*x))) + ((-16.11)*(x**3))` | using a localized gaussian with a medium frequency sine and a cubic polynomial to explore different spatial variations |
| 3 |  | 8.4914e+01 | +7.0035e+01 | +6.8775e+01 | 1.8931e+00 | -1.9130e-01 | rational,tanh/step,trig | `((3.09)*(1.00/(1.00 + 200.00*(x - 0.20)**2))) + ((2.89)*(tanh(15.00*(x - 0.80)))) + ((-1.35)*(sin(7.00*pi*x)))` | a mix of localized rational and step functions with a high-frequency sine to cover a range of spatial scales and behaviors |

### Iteration 19 — `local_improvement_only`

- feedback: prompt prev MSE `1.4879e+01`, 직전 선택 MSE `1.4879e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `3.6739e+00`, best-so-far `3.5852e+00`
- selected f 직접 비교: MSE `3.6637e+00`, NMSE `8.1324e-02`, corr `9.5862e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 8.6745e+01 | +8.3071e+01 | +7.1866e+01 | 1.9197e+00 | -1.6907e-01 | gaussian/exp,tanh/step,trig | `((-5.07)*(exp(-100.00*(x - 0.40)**2))) + ((-2.34)*(sin(3.00*pi*x))) + ((-1.15)*(tanh(30.00*(x - 0.70))))` | Combining a localized Gaussian, a higher frequency sine, and a smooth step to capture diverse spatial features. |
| 2 | Y | 3.6739e+00 | +0.0000e+00 | -1.1205e+01 | 8.1324e-02 | 9.5862e-01 | polynomial,rational,trig | `((-11.94)*(1.00/(1.00 + 100.00*(x - 0.60)**2))) + ((2.25)*(cos(pi*x))) + ((-10.76)*(x**2))` | Mixing a rational bump, a cosine, and a polynomial for a more varied basis. |
| 3 |  | 1.0924e+01 | +7.2497e+00 | -3.9555e+00 | 2.4132e-01 | 8.7176e-01 | gaussian/exp,tanh/step,trig | `((6.89)*(exp(-50.00*(x - 0.30)**2) * sin(2.00*pi*x))) + ((-0.90)*(tanh(40.00*(x - 0.20)))) + ((-14.88)*(x))` | A candidate featuring a product of localized and global shapes, a different smooth step, and a linear term. |

### Iteration 20 — `global_best_update`

- feedback: prompt prev MSE `3.6739e+00`, 직전 선택 MSE `3.6739e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `3.2533e+00`, best-so-far `3.2533e+00`
- selected f 직접 비교: MSE `3.2272e+00`, NMSE `7.1634e-02`, corr `9.6405e-01`
- note: 이 시행에서 전역 best가 갱신됨.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 1.2125e+01 | +8.8714e+00 | +8.4508e+00 | 2.7242e-01 | 8.7031e-01 | rational,tanh/step,trig | `((-3.03)*(tanh(100.00*(x - 0.40)))) + ((-14.06)*(1.00/(1.00 + 50.00*(x - 0.70)**2))) + ((-1.45)*(sin(3.00*pi*x)))` | Diverse shapes including smooth steps, localized rational, and higher frequency Fourier, differing from previous focused rational/polynomial attempt. |
| 2 |  | 1.6573e+01 | +1.3319e+01 | +1.2899e+01 | 3.7224e-01 | 8.3231e-01 | gaussian/exp,polynomial,trig | `((2.90)*(exp(-((x - 0.30)/0.10)**2))) + ((-24.06)*(x**3)) + ((4.86)*(cos(2.00*pi*x)))` | Mix of localized Gaussian, polynomial, and Fourier terms to explore different shape characteristics. |
| 3 | Y | 3.2533e+00 | +0.0000e+00 | -4.2062e-01 | 7.1634e-02 | 9.6405e-01 | gaussian/exp,polynomial,tanh/step,trig | `((-1.72)*(tanh(50.00*(x - 0.20)) - tanh(50.00*(x - 0.80)))) + ((24.98)*(exp(-((x - 0.50)/0.20)**2)*cos(pi*x))) + ((-13.66)*(x**2))` | Includes a step-like combination, a localized product, and a polynomial, offering varied complexity. |

### Iteration 21 — `global_best_update`

- feedback: prompt prev MSE `3.2533e+00`, 직전 선택 MSE `3.2533e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `2.7767e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `2.7464e+00`, NMSE `6.0963e-02`, corr `9.6912e-01`
- note: 이 시행에서 전역 best가 갱신됨.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 2.7767e+00 | +0.0000e+00 | -4.7662e-01 | 6.0963e-02 | 9.6912e-01 | gaussian/exp,tanh/step,trig | `((-0.46)*(tanh(50.00*(x - 0.20)) - tanh(50.00*(x - 0.80)))) + ((25.98)*(exp(-((x - 0.50)/0.20)**2)*cos(pi*x))) + ((-12.54)*(x))` | Candidate 1 combines smooth step, Gaussian-cosine product, and linear terms for diverse localized and global effects. |
| 2 |  | 1.5228e+01 | +1.2451e+01 | +1.1975e+01 | 3.3773e-01 | 8.1516e-01 | gaussian/exp,tanh/step,trig | `((-4.00)*(tanh(30.00*(x - 0.15)))) + ((-14.12)*(exp(-((x - 0.70)/0.15)**2))) + ((-2.90)*(cos(2.00*pi*x)))` | Candidate 2 offers a single smooth step, a localized Gaussian, and a higher frequency cosine for varied shape representation. |
| 3 |  | 1.4990e+01 | +1.2214e+01 | +1.1737e+01 | 3.3217e-01 | 8.2108e-01 | gaussian/exp,polynomial,tanh/step | `((-1.58)*(tanh(40.00*(x - 0.30)) - tanh(40.00*(x - 0.70)))) + ((-0.12)*(exp(-((x - 0.30)/0.10)**2) + exp(-((x - 0.70)/0.10)**2))) + ((-17.43)*(x**2))` | Candidate 3 uses a double smooth step, two localized Gaussians, and a quadratic term to capture distinct localized and global features. |

### Iteration 22 — `no_improvement`

- feedback: prompt prev MSE `2.7767e+00`, 직전 선택 MSE `2.7767e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `2.5156e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `2.5344e+01`, NMSE `5.6256e-01`, corr `7.8134e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 2.5156e+01 | +0.0000e+00 | +2.2379e+01 | 5.6256e-01 | 7.8134e-01 | gaussian/exp,tanh/step,trig | `((-3.02)*(tanh(50.00*(x - 0.20)) - tanh(50.00*(x - 0.80)))) + ((-2.32)*(exp(-((x - 0.50)/0.20)**2))) + ((8.22)*(cos(pi*x)))` | Smooth step and Gaussian bump combined with cosine for diverse localized and global features. |
| 2 |  | 4.1029e+01 | +1.5873e+01 | +3.8253e+01 | 9.1019e-01 | 6.8533e-01 | gaussian/exp,tanh/step,trig | `((-7.01)*(tanh(30.00*(x - 0.30)))) + ((-5.27)*(exp(-((x - 0.70)/0.10)**2)*sin(3.00*pi*x)))` | A combination of a smooth step and a localized Gaussian-trig product, emphasizing SMIX diversity. |
| 3 |  | 2.6947e+01 | +1.7908e+00 | +2.4170e+01 | 6.0027e-01 | 8.2924e-01 | rational,trig | `((-12.86)*(1.00/(1.00 + 100.00*(x - 0.50)**2))) + ((7.37)*(sin(2.00*pi*x))) + ((-34.24)*((x-0.50)**3))` | A mix of rational bump, Fourier, and polynomial terms for shape diversity. |

### Iteration 23 — `local_improvement_only`

- feedback: prompt prev MSE `2.5156e+01`, 직전 선택 MSE `2.5156e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `4.3607e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `4.3393e+00`, NMSE `9.6321e-02`, corr `9.5530e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 4.3607e+00 | +0.0000e+00 | -2.0795e+01 | 9.6321e-02 | 9.5530e-01 | gaussian/exp,tanh/step,trig | `((-17.80)*(exp(-((x - 0.50) / 0.20)**2))) + ((-7.60)*(cos(2.00 * pi * x))) + ((-6.70)*(tanh(50.00 * (x - 0.50))))` | Combination of a localized Gaussian, a higher frequency cosine, and a smooth step to capture diverse spatial structures suggested by the diversity buckets and forced-vs-zero effect |
| 2 |  | 1.3766e+01 | +9.4055e+00 | -1.1390e+01 | 3.0490e-01 | 8.3566e-01 | polynomial,tanh/step,trig | `((-1.79)*(tanh(50.00 * (x - 0.20)) - tanh(50.00 * (x - 0.80)))) + ((2.90)*(cos(pi * x))) + ((-13.17)*(x**2))` | This candidate uses a smooth step combination, a fundamental cosine, and a quadratic polynomial to capture both localized and global forcing characteristics, aiming for shape diver |
| 3 |  | 2.4466e+01 | +2.0105e+01 | -6.9029e-01 | 5.4997e-01 | 7.3833e-01 | gaussian/exp,trig | `((1.48)*(exp(-((x - 0.30) / 0.15)**2))) + ((-0.14)*(sin(3.00 * pi * x))) + ((-20.64)*(1.00 / (1.00 + 100.00 * (x - 0.70)**2)))` | This candidate proposes two distinct localized forcing shapes (Gaussian and rational bump) and a higher frequency sine wave, emphasizing localized and non-trivial spatial variation |

### Iteration 24 — `no_improvement,underfilled_candidates`

- feedback: prompt prev MSE `4.3607e+00`, 직전 선택 MSE `4.3607e+00`
- raw/eval: parse_ok `True`, valid_pair_count `1`, raw candidates `1`, evaluated `1`
- selected: candidate `1`, current min MSE `2.5876e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `2.6027e+01`, NMSE `5.7773e-01`, corr `8.3597e-01`
- note: 직전/전역 best 대비 개선 없음. 요청한 3개 중 평가 가능한 후보가 1개뿐이라 탐색 예산이 줄어듦.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 2.5876e+01 | +0.0000e+00 | +2.1515e+01 | 5.7773e-01 | 8.3597e-01 | gaussian/exp,tanh/step,trig | `((-3.86)*(exp(-((x - 0.50) / 0.10)**2))) + ((6.29)*(sin(2.00 * pi * x))) + ((-4.88)*(tanh(50.00 * (x - 0.20))))` | A mix of localized Gaussian, Fourier, and a shifted smooth step to capture diverse spatial features. |

### Iteration 25 — `local_improvement_only`

- feedback: prompt prev MSE `2.5876e+01`, 직전 선택 MSE `2.5876e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `5.9411e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `6.2263e+00`, NMSE `1.3820e-01`, corr `9.3562e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 2.5876e+01 | +1.9935e+01 | +0.0000e+00 | 5.7773e-01 | 8.3597e-01 | gaussian/exp,tanh/step,trig | `((-3.86)*(exp(-((x - 0.50) / 0.10)**2))) + ((6.29)*(sin(2.00 * pi * x))) + ((-4.88)*(tanh(50.00 * (x - 0.20))))` | Previous attempt's terms seem to capture features of the forcing, aiming for a similar but slightly different combination. |
| 2 |  | 2.6645e+01 | +2.0704e+01 | +7.6949e-01 | 5.9556e-01 | 8.4586e-01 | gaussian/exp,tanh/step,trig | `((2.78)*(exp(-((x - 0.50) / 0.15)**2))) + ((18.80)*(cos(pi * x))) + ((10.31)*(tanh(30.00 * (x - 0.70))))` | Exploring different spatial localization and frequencies for the forcing components. |
| 3 | Y | 5.9411e+00 | +0.0000e+00 | -1.9935e+01 | 1.3820e-01 | 9.3562e-01 | gaussian/exp,polynomial,tanh/step,trig | `((-5.73)*(exp(-((x - 0.30) / 0.10)**2))) + ((-4.32)*(sin(4.00 * pi * x))) + ((-3.83)*(tanh(20.00 * (x - 0.50)))) + ((-15.70)*(x**2))` | Introducing a polynomial term and higher frequency sine for a more complex mix of shapes. |

### Iteration 26 — `local_improvement_only`

- feedback: prompt prev MSE `5.9411e+00`, 직전 선택 MSE `5.9411e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `4.3899e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `4.3926e+00`, NMSE `9.7504e-02`, corr `9.5313e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 2.5126e+01 | +2.0736e+01 | +1.9185e+01 | 5.6363e-01 | 8.9525e-01 | gaussian/exp,tanh/step,trig | `((-17.02)*(exp(-((x - 0.40) / 0.10)**2))) + ((-5.15)*(sin(4.00 * pi * x))) + ((-9.63)*(tanh(20.00 * (x - 0.50))))` | Combination of localized Gaussian, global oscillatorysin, and global smooth tanh to capture diverse features. |
| 2 | Y | 4.3899e+00 | +0.0000e+00 | -1.5512e+00 | 9.7504e-02 | 9.5313e-01 | gaussian/exp,polynomial,trig | `((-2.45)*(cos(3.00 * pi * x))) + ((-16.52)*(x**3)) + ((-8.43)*(exp(-((x - 0.60) / 0.20)**2)))` | Mix of global cosine, polynomial, and a broader localized Gaussian to explore different spatial behaviors. |
| 3 |  | 1.9270e+01 | +1.4880e+01 | +1.3329e+01 | 4.3178e-01 | 8.1684e-01 | tanh/step,trig | `((-2.74)*(tanh(30.00 * (x - 0.30)))) + ((1.24)*(sin(2.00 * pi * x))) + ((-14.83)*(1.00 / (1.00 + 100.00 * (x - 0.70)**2)))` | Intended to capture a sharp step, a lower frequency oscillation, and a narrow localized bump. |

### Iteration 27 — `no_improvement`

- feedback: prompt prev MSE `4.3899e+00`, 직전 선택 MSE `4.3899e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `5.3838e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `5.4814e+00`, NMSE `1.2167e-01`, corr `9.3720e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 3.8765e+01 | +3.3382e+01 | +3.4376e+01 | 8.6542e-01 | 6.7071e-01 | gaussian/exp,tanh/step,trig | `((-6.94)*(tanh(20.00 * (x - 0.30)))) + ((-2.63)*(exp(-((x - 0.50) / 0.15)**2))) + ((1.47)*(cos(4.00 * pi * x)))` | A combination of a smooth step, a Gaussian bump, and a higher frequency cosine term to capture diverse spatial features. |
| 2 | Y | 5.3838e+00 | +0.0000e+00 | +9.9386e-01 | 1.2167e-01 | 9.3720e-01 | polynomial,tanh/step,trig | `((5.36)*(tanh(30.00 * (x - 0.70)))) + ((-18.52)*(x**3)) + ((7.89)*(sin(2.00 * pi * x)))` | A mix of a steep tanh step, a cubic polynomial, and a mid-frequency sine wave for varied spatial effects. |
| 3 |  | 1.4350e+01 | +8.9662e+00 | +9.9601e+00 | 3.2511e-01 | 8.5442e-01 | gaussian/exp,tanh/step,trig | `((-7.08)*(exp(-((x - 0.20) / 0.10)**2))) + ((7.19)*(tanh(15.00 * (x - 0.80)))) + ((15.48)*(cos(pi * x)))` | A localized Gaussian, a gentler tanh step, and a low-frequency cosine to explore different scales and localization. |

### Iteration 28 — `no_improvement,exact_repeat,underfilled_candidates`

- feedback: prompt prev MSE `5.3838e+00`, 직전 선택 MSE `5.3838e+00`
- raw/eval: parse_ok `True`, valid_pair_count `1`, raw candidates `1`, evaluated `1`
- selected: candidate `1`, current min MSE `5.3838e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `5.4814e+00`, NMSE `1.2167e-01`, corr `9.3720e-01`
- note: 직전/전역 best 대비 개선 없음. 선택식이 직전 시행과 정확히 반복됨. 요청한 3개 중 평가 가능한 후보가 1개뿐이라 탐색 예산이 줄어듦.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 5.3838e+00 | +0.0000e+00 | +0.0000e+00 | 1.2167e-01 | 9.3720e-01 | polynomial,tanh/step,trig | `((5.36)*(tanh(30.00*(x - 0.70)))) + ((-18.52)*(x**3)) + ((7.89)*(sin(2.00*pi*x)))` | The previous attempt was successful, retaining its core components while potentially refining coefficients or exploring minor variations if allowed. |

### Iteration 29 — `no_improvement,exact_repeat`

- feedback: prompt prev MSE `5.3838e+00`, 직전 선택 MSE `5.3838e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `5.3838e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `5.4814e+00`, NMSE `1.2167e-01`, corr `9.3720e-01`
- note: 직전/전역 best 대비 개선 없음. 선택식이 직전 시행과 정확히 반복됨.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 5.3838e+00 | +0.0000e+00 | +0.0000e+00 | 1.2167e-01 | 9.3720e-01 | polynomial,tanh/step,trig | `((5.36)*(tanh(30.00*(x - 0.70)))) + ((-18.52)*(x**3)) + ((7.89)*(sin(2.00*pi*x)))` | Mixed global and localized shapes with smooth transitions. |
| 2 |  | 1.6549e+01 | +1.1165e+01 | +1.1165e+01 | 3.6621e-01 | 8.0654e-01 | gaussian/exp,trig | `((-2.35)*(exp(-((x - 0.50)/0.10)**2))) + ((-3.48)*(sin(pi*x))) + ((-26.81)*((x - 0.20)**2))` | Combination of localized Gaussian, periodic, and polynomial. |
| 3 |  | 5.8916e+01 | +5.3532e+01 | +5.3532e+01 | 1.3272e+00 | 2.2809e-01 | rational,tanh/step,trig | `((-33.35)*(1.00/(1.00 + 50.00*(x - 0.30)**2))) + ((-13.51)*(tanh(20.00*(x - 0.80)))) + ((-16.43)*(cos(3.00*pi*x)))` | Diverse localized rational and step functions combined with a higher frequency cosine. |

### Iteration 30 — `no_improvement`

- feedback: prompt prev MSE `5.3838e+00`, 직전 선택 MSE `5.3838e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `5.3838e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `5.4814e+00`, NMSE `1.2167e-01`, corr `9.3720e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 5.3838e+00 | +0.0000e+00 | -4.4409e-15 | 1.2167e-01 | 9.3720e-01 | polynomial,tanh/step,trig | `((5.36)*(tanh(30.00*(x - 0.70)))) + ((7.89)*(sin(2.00*pi*x))) + ((-18.52)*(x**3))` | Mix of localized smooth step, global sine wave, and polynomial for diverse basis coverage. |
| 2 |  | 1.5891e+01 | +1.0508e+01 | +1.0508e+01 | 3.5477e-01 | 8.0538e-01 | gaussian/exp,polynomial,trig | `((-2.23)*(exp(-((x-0.50)/0.10)**2))) + ((1.35)*(sin(3.00*pi*x))) + ((-19.39)*(x**2))` | Introduced a localized Gaussian bump and a different frequency sine wave, along with a lower order polynomial. |
| 3 |  | 8.6436e+00 | +3.2598e+00 | +3.2598e+00 | 1.9056e-01 | 8.9977e-01 | rational,trig | `((-9.43)*(1.00/(1.00 + 50.00*(x - 0.70)**2))) + ((2.63)*(cos(pi*x))) + ((-6.75)*(x))` | Incorporated a localized rational bump, a cosine wave, and a linear polynomial. |

### Iteration 31 — `no_improvement`

- feedback: prompt prev MSE `5.3838e+00`, 직전 선택 MSE `5.3838e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `8.4778e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `8.5471e+00`, NMSE `1.8972e-01`, corr `9.0150e-01`
- note: 직전/전역 best 대비 개선 없음. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 2.8821e+01 | +2.0343e+01 | +2.3437e+01 | 6.5031e-01 | 8.0033e-01 | rational,tanh/step,trig | `((0.21)*(tanh(30.00*(x - 0.70)))) + ((8.62)*(sin(2.00*pi*x))) + ((-12.56)*(1.00/(1.00 + 100.00*(x - 0.50)**2)))` | Combined smooth step, Fourier, and rational bump for diversity. |
| 2 | Y | 8.4778e+00 | +0.0000e+00 | +3.0940e+00 | 1.8972e-01 | 9.0150e-01 | gaussian/exp,polynomial,trig | `((-2.98)*(exp(-((x - 0.30)/0.10)**2))) + ((-5.09)*(cos(3.00*pi*x))) + ((-19.41)*(x**2))` | Localized Gaussian, Fourier, and polynomial for shape diversity. |
| 3 |  | 3.0309e+01 | +2.1831e+01 | +2.4925e+01 | 6.7462e-01 | 5.8889e-01 | tanh/step,trig | `((1.17)*(tanh(20.00*(x - 0.20)))) + ((-8.26)*(tanh(20.00*(x - 0.80)))) + ((-18.59)*(sin(pi*x)))` | Two smooth steps and a low-frequency Fourier term. |

### Iteration 32 — `no_improvement`

- feedback: prompt prev MSE `8.4778e+00`, 직전 선택 MSE `8.4778e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `1.2492e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `1.2545e+01`, NMSE `2.7846e-01`, corr `8.5065e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 8.0152e+01 | +6.7659e+01 | +7.1674e+01 | 1.7705e+00 | 3.4727e-01 | gaussian/exp,tanh/step,trig | `((-10.84)*(exp(-((x - 0.40)/0.10)**2))) + ((5.21)*(cos(5.00*pi*x))) + ((-3.52)*(tanh(20.00*(x - 0.70))))` | Combining a localized Gaussian, a higher frequency cosine, and a smooth step for shape diversity and capturing varied features. |
| 2 |  | 1.7407e+01 | +4.9152e+00 | +8.9297e+00 | 3.9850e-01 | 8.0944e-01 | polynomial,rational,trig | `((-24.16)*(x**3)) + ((-4.66)*(sin(4.00*pi*x))) + ((1.00)*(1.00/(1.00 + 50.00*(x - 0.20)**2)))` | A mix of polynomial, sine, and a localized rational bump for diverse shape representation. |
| 3 | Y | 1.2492e+01 | +0.0000e+00 | +4.0145e+00 | 2.7846e-01 | 8.5065e-01 | gaussian/exp,polynomial,tanh/step,trig | `((7.83)*(exp(-((x - 0.60)/0.15)**2) * sin(3.00*pi*x))) + ((-0.20)*(tanh(15.00*(x - 0.30)) - tanh(15.00*(x - 0.70)))) + ((-18.28)*(x**2))` | Utilizing a product of shapes and a difference of tanh's for more complex localized features, alongside a simple polynomial. |

### Iteration 33 — `no_improvement`

- feedback: prompt prev MSE `1.2492e+01`, 직전 선택 MSE `1.2492e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `1.4793e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `1.4763e+01`, NMSE `3.2769e-01`, corr `8.2491e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 1.4793e+01 | +0.0000e+00 | +2.3004e+00 | 3.2769e-01 | 8.2491e-01 | gaussian/exp,polynomial,tanh/step,trig | `((1.36)*(exp(-((x - 0.50) / 0.10)**2) * sin(5.00 * pi * x))) + ((-1.90)*(tanh(20.00 * (x - 0.30)) - tanh(20.00 * (x - 0.70)))) + ((-17.31)*(x**2))` | Mixed shapes including localized Gaussian, smooth step combo, and polynomial. |
| 2 |  | 1.9469e+01 | +4.6759e+00 | +6.9764e+00 | 4.3811e-01 | 8.5564e-01 | gaussian/exp,tanh/step,trig | `((-1.93)*(sin(7.00 * pi * x))) + ((-16.52)*(exp(-((x - 0.20) / 0.15)**2))) + ((-12.30)*(tanh(10.00 * (x - 0.50))))` | Combination of high frequency sin, localized Gaussian, and smooth step. |
| 3 |  | 1.5937e+01 | +1.1444e+00 | +3.4448e+00 | 3.5056e-01 | 8.2718e-01 | gaussian/exp,trig | `((-4.80)*(exp(-((x - 0.80) / 0.10)**2) * cos(3.00 * pi * x))) + ((0.61)*(1.00 / (1.00 + 50.00 * (x - 0.50)**2))) + ((-14.88)*(x))` | Includes localized Gaussian product, rational bump, and linear term. |

### Iteration 34 — `local_improvement_only`

- feedback: prompt prev MSE `1.4793e+01`, 직전 선택 MSE `1.4793e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `4.3304e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `4.6907e+00`, NMSE `1.0412e-01`, corr `9.5196e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 4.3304e+00 | +0.0000e+00 | -1.0462e+01 | 1.0412e-01 | 9.5196e-01 | gaussian/exp,tanh/step,trig | `((-14.07)*(exp(-((x - 0.50) / 0.20)**2))) + ((-6.05)*(sin(3.00 * pi * x))) + ((-6.80)*(tanh(30.00 * (x - 0.50))))` | combination of localized bump, fourier, and smooth step for diverse shape exploration |
| 2 |  | 2.6782e+01 | +2.2451e+01 | +1.1989e+01 | 5.9643e-01 | 6.8746e-01 | gaussian/exp,polynomial,trig | `((-0.10)*(cos(4.00 * pi * x))) + ((-20.66)*(x**3)) + ((-1.11)*(exp(-((x - 0.20) / 0.10)**2) + exp(-((x - 0.80) / 0.10)**2)))` | mix of fourier, polynomial, and multiple localized features |
| 3 |  | 1.8515e+01 | +1.4185e+01 | +3.7222e+00 | 4.1853e-01 | 8.3684e-01 | tanh/step,trig | `((-3.67)*(1.00 / (1.00 + 50.00 * (x - 0.50)**2))) + ((7.42)*(sin(2.00 * pi * x))) + ((-4.07)*(tanh(15.00 * (x - 0.20)))) + ((1.80)*(tanh(15.00 * (x - 0.80))))` | includes rational bump, fourier, and multiple smooth steps for rich structure |

### Iteration 35 — `no_improvement`

- feedback: prompt prev MSE `4.3304e+00`, 직전 선택 MSE `4.3304e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `4.3304e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `4.6907e+00`, NMSE `1.0412e-01`, corr `9.5196e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 4.3304e+00 | +0.0000e+00 | +8.8818e-16 | 1.0412e-01 | 9.5196e-01 | gaussian/exp,tanh/step,trig | `((-14.07)*(exp(-((x - 0.50) / 0.20)**2))) + ((-6.80)*(tanh(30.00 * (x - 0.50)))) + ((-6.05)*(sin(3.00 * pi * x)))` | This candidate combines a localized Gaussian bump, a smooth step transition, and a higher-frequency sine wave, aiming to capture diverse features in the forcing term. |
| 2 |  | 2.2064e+01 | +1.7734e+01 | +1.7734e+01 | 4.9382e-01 | 7.6009e-01 | gaussian/exp,tanh/step,trig | `((-2.80)*(sin(pi * x))) + ((-5.23)*(tanh(10.00 * (x - 0.30)))) + ((-8.64)*(exp(-((x - 0.70) / 0.10)**2)))` | This candidate offers a combination of global sinusoidal behavior, a non-symmetric smooth step, and a localized Gaussian feature, diversifying from the previous attempt. |
| 3 |  | 2.2133e+01 | +1.7803e+01 | +1.7803e+01 | 4.9545e-01 | 8.3693e-01 | rational,tanh/step,trig | `((-6.36)*(1.00/(1.00 + 100.00*(x - 0.50)**2))) + ((6.61)*(sin(2.00 * pi * x))) + ((-4.10)*(tanh(20.00 * (x - 0.20))))` | This candidate introduces a rational bump shape, a different frequency sine wave, and a shifted tanh, providing further diversity in the explored forcing function shapes. |

### Iteration 36 — `no_improvement`

- feedback: prompt prev MSE `4.3304e+00`, 직전 선택 MSE `4.3304e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `7.6623e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `7.7077e+00`, NMSE `1.7109e-01`, corr `9.2492e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 3.3613e+01 | +2.5950e+01 | +2.9282e+01 | 7.4779e-01 | 9.0168e-01 | gaussian/exp,tanh/step,trig | `((-1.21)*(sin(2.00 * pi * x))) + ((-7.73)*(tanh(20.00 * (x - 0.50)))) + ((-10.75)*(exp(-((x - 0.50) / 0.10)**2)))` | Balanced mix of global sine, localized tanh step, and localized Gaussian bump. |
| 2 |  | 2.4488e+01 | +1.6826e+01 | +2.0158e+01 | 5.4836e-01 | 8.2467e-01 | tanh/step,trig | `((-4.17)*(cos(3.00 * pi * x))) + ((-8.88)*(tanh(10.00 * (x - 0.30)))) + ((1.03)*(tanh(10.00 * (x - 0.70))))` | Global cosine combined with two localized tanh steps, providing shape diversity. |
| 3 | Y | 7.6623e+00 | +0.0000e+00 | +3.3319e+00 | 1.7109e-01 | 9.2492e-01 | gaussian/exp,polynomial,tanh/step,trig | `((-6.12)*(sin(pi * x) * exp(-((x - 0.50) / 0.20)**2))) + ((-3.63)*(tanh(30.00 * (x - 0.50)))) + ((-11.98)*(x**2))` | Localized product of sine and Gaussian, a smooth step, and a polynomial term for broad coverage. |

### Iteration 37 — `no_improvement`

- feedback: prompt prev MSE `7.6623e+00`, 직전 선택 MSE `7.6623e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `9.1218e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `9.1989e+00`, NMSE `2.0419e-01`, corr `9.1543e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 9.1218e+00 | +0.0000e+00 | +1.4596e+00 | 2.0419e-01 | 9.1543e-01 | gaussian/exp,polynomial,tanh/step,trig | `((-3.87)*(tanh(30.00 * (x - 0.50)))) + ((-7.94)*(sin(pi * x) * exp(-((x - 0.50) / 0.20)**2))) + ((-12.70)*(x**3))` | Mixed localized and smooth step shapes, exploring higher-order polynomials. |
| 2 |  | 4.1789e+01 | +3.2667e+01 | +3.4127e+01 | 9.1783e-01 | 3.0114e-01 | gaussian/exp,tanh/step,trig | `((5.59)*(exp(-((x - 0.50) / 0.30)**2))) + ((3.22)*(sin(3.00*pi*x))) + ((-10.85)*(tanh(20.00 * x)))` | Combination of localized gaussian, higher frequency sine, and asymmetric smooth step. |
| 3 |  | 2.7507e+01 | +1.8385e+01 | +1.9845e+01 | 6.0441e-01 | 6.3108e-01 | rational,tanh/step,trig | `((-7.20)*(1.00/(1.00 + 100.00*(x-0.50)**2))) + ((-5.87)*(cos(2.00*pi*x))) + ((-7.68)*(tanh(15.00 * (x - 0.20))))` | Introduces a rational bump and a shifted smooth step, with a different cosine frequency. |

### Iteration 38 — `no_improvement,exact_repeat,underfilled_candidates`

- feedback: prompt prev MSE `9.1218e+00`, 직전 선택 MSE `9.1218e+00`
- raw/eval: parse_ok `True`, valid_pair_count `1`, raw candidates `1`, evaluated `1`
- selected: candidate `1`, current min MSE `9.1218e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `9.1989e+00`, NMSE `2.0419e-01`, corr `9.1543e-01`
- note: 직전/전역 best 대비 개선 없음. 선택식이 직전 시행과 정확히 반복됨. 요청한 3개 중 평가 가능한 후보가 1개뿐이라 탐색 예산이 줄어듦.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 9.1218e+00 | +0.0000e+00 | +0.0000e+00 | 2.0419e-01 | 9.1543e-01 | gaussian/exp,polynomial,tanh/step,trig | `((-3.87)*(tanh(30.00 * (x - 0.50)))) + ((-7.94)*(sin(pi * x) * exp(-((x - 0.50) / 0.20)**2))) + ((-12.70)*(x**3))` | Candidate combines a smooth step, a localized Gaussian-modulated sine wave, and a polynomial term to cover different aspects of the forcing function, aiming for diversity and captu |

### Iteration 39 — `no_improvement,underfilled_candidates,validation_error`

- feedback: prompt prev MSE `9.1218e+00`, 직전 선택 MSE `9.1218e+00`
- raw/eval: parse_ok `True`, valid_pair_count `2`, raw candidates `2`, evaluated `2`
- selected: candidate `1`, current min MSE `9.1218e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `9.1989e+00`, NMSE `2.0419e-01`, corr `9.1543e-01`
- note: 직전/전역 best 대비 개선 없음. 요청한 3개 중 평가 가능한 후보가 2개뿐이라 탐색 예산이 줄어듦. strict validation 오류가 있어 일부 후보가 버려짐.
- validation errors: `["'np.tanh(a * (x0 - 0.5))': name 'a' is not allowed"]`

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 9.1218e+00 | +0.0000e+00 | +0.0000e+00 | 2.0419e-01 | 9.1543e-01 | gaussian/exp,polynomial,tanh/step,trig | `((-3.87)*(tanh(30.00 * (x - 0.50)))) + ((-7.94)*(exp(-((x - 0.50) / 0.20)**2) * sin(pi * x))) + ((-12.70)*(x**3))` | Diverse shapes including smooth step, localized Gaussian product with sine, and polynomial to capture different aspects of the forcing. |
| 2 |  | 2.2759e+01 | +1.3637e+01 | +1.3637e+01 | 5.1389e-01 | 8.2003e-01 | gaussian/exp,tanh/step,trig | `((-5.54)*(tanh(15.00 * (x - 0.25)))) + ((3.95)*(tanh(15.00 * (x - 0.75)))) + ((2.54)*(exp(-((x - 0.50) / 0.10)**2))) + ((7.43)*(sin(2.00 * pi * x)))` | Focuses on multiple localized smooth steps and a narrower Gaussian, with a higher frequency sine. |

### Iteration 40 — `no_improvement`

- feedback: prompt prev MSE `9.1218e+00`, 직전 선택 MSE `9.1218e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `1.5625e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `1.5796e+01`, NMSE `3.5063e-01`, corr `8.0962e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 3.2786e+01 | +1.7161e+01 | +2.3664e+01 | 7.2887e-01 | 5.3437e-01 | gaussian/exp,tanh/step,trig | `((-5.89)*(tanh(20.00 * (x - 0.20)))) + ((-6.65)*(exp(-((x - 0.50) / 0.15)**2))) + ((-4.80)*(sin(3.00 * pi * x)))` | Mixed shapes including a smooth step, a Gaussian bump, and a sine wave to capture diverse forcing effects. |
| 2 | Y | 1.5625e+01 | +0.0000e+00 | +6.5034e+00 | 3.5063e-01 | 8.0962e-01 | gaussian/exp,polynomial,tanh/step,trig | `((1.04)*(tanh(25.00 * (x - 0.70)))) + ((8.58)*(exp(-((x - 0.80) / 0.10)**2) * cos(2.00 * pi * x))) + ((-21.45)*(x**2))` | Combines a smooth step, a localized Gaussian-cosine product, and a polynomial for varied forcing. |
| 3 |  | 2.1091e+01 | +5.4661e+00 | +1.1969e+01 | 4.7248e-01 | 7.7755e-01 | gaussian/exp,tanh/step,trig | `((-4.97)*(tanh(35.00 * (x - 0.40)))) + ((-3.86)*(exp(-((x - 0.60) / 0.20)**2))) + ((-4.67)*(sin(pi * x)))` | A simpler combination of a smooth step, Gaussian, and a single sine wave. |

### Iteration 41 — `local_improvement_only`

- feedback: prompt prev MSE `1.5625e+01`, 직전 선택 MSE `1.5625e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `1.4100e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `1.4019e+01`, NMSE `3.1119e-01`, corr `8.3125e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 6.1960e+01 | +4.7860e+01 | +4.6335e+01 | 1.3831e+00 | 6.8437e-01 | gaussian/exp,tanh/step,trig | `((-3.21)*(tanh(20.00 * (x - 0.60)))) + ((-14.25)*(exp(-((x - 0.80) / 0.05)**2))) + ((3.04)*(cos(2.00 * pi * x)))` | Combination of smooth step, Gaussian bump, and cosine for diverse representation. |
| 2 |  | 2.6486e+01 | +1.2386e+01 | +1.0861e+01 | 5.9130e-01 | 7.0037e-01 | gaussian/exp,polynomial,trig | `((-21.43)*(x**3)) + ((-1.95)*(exp(-((x - 0.50) / 0.20)**2) * sin(5.00 * pi * x)))` | Mix of a global polynomial and a localized modulated Gaussian. |
| 3 | Y | 1.4100e+01 | +0.0000e+00 | -1.5250e+00 | 3.1119e-01 | 8.3125e-01 | gaussian/exp,tanh/step | `((1.14)*(tanh(30.00 * (x - 0.30)))) + ((6.11)*(exp(-((x - 0.20) / 0.10)**2))) + ((-17.03)*(x))` | Combination of two localized shapes and a linear term. |

### Iteration 42 — `no_improvement,underfilled_candidates,validation_error`

- feedback: prompt prev MSE `1.4100e+01`, 직전 선택 MSE `1.4100e+01`
- raw/eval: parse_ok `True`, valid_pair_count `2`, raw candidates `2`, evaluated `2`
- selected: candidate `1`, current min MSE `1.6765e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `1.6768e+01`, NMSE `3.7221e-01`, corr `7.9813e-01`
- note: 직전/전역 best 대비 개선 없음. 요청한 3개 중 평가 가능한 후보가 2개뿐이라 탐색 예산이 줄어듦. strict validation 오류가 있어 일부 후보가 버려짐.
- validation errors: `["'5*x0': top-level numeric fitted coefficient is not allowed"]`

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 1.6765e+01 | +0.0000e+00 | +2.6652e+00 | 3.7221e-01 | 7.9813e-01 | gaussian/exp,polynomial,tanh/step | `((-2.36)*(tanh(30.00*(x - 0.30)))) + ((-1.71)*(exp(-((x - 0.20) / 0.10)**2))) + ((-15.39)*(x**2))` | smooth_step_combo, polynomial |
| 2 |  | 1.7481e+01 | +7.1567e-01 | +3.3809e+00 | 3.9356e-01 | 8.7210e-01 | gaussian/exp,trig | `((-0.83)*(sin(4.00*pi*x))) + ((-17.13)*(exp(-((x - 0.70) / 0.15)**2))) + ((-64.81)*((x-0.50)**3))` | smooth_step_combo, polynomial |

### Iteration 43 — `local_improvement_only`

- feedback: prompt prev MSE `1.6765e+01`, 직전 선택 MSE `1.6765e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `7.5697e+00`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `7.9087e+00`, NMSE `1.7555e-01`, corr `9.3026e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 1.6765e+01 | +9.1958e+00 | +0.0000e+00 | 3.7221e-01 | 7.9813e-01 | gaussian/exp,polynomial,tanh/step | `((-2.36)*(tanh(30.00*(x - 0.30)))) + ((-1.71)*(exp(-((x - 0.20) / 0.10)**2))) + ((-15.39)*(x**2))` | Mixed candidate with smooth step, Gaussian, and polynomial terms to capture diverse forcing characteristics, differing from the previous attempt's coefficients. |
| 2 | Y | 7.5697e+00 | +0.0000e+00 | -9.1958e+00 | 1.7555e-01 | 9.3026e-01 | gaussian/exp,tanh/step,trig | `((-9.27)*(sin(1.00 * pi * x))) + ((-7.09)*(tanh(20.00 * (x - 0.50)))) + ((1.03)*(exp(-((x - 0.70) / 0.10)**2)))` | Localized candidate combining a global Fourier term with localized step and bump functions to explore spatial diversity. |
| 3 |  | 4.1684e+01 | +3.4114e+01 | +2.4919e+01 | 9.4061e-01 | 5.4323e-01 | tanh/step,trig | `((-30.80)*(1.00 / (1.00 + 50.00 * (x - 0.40)**2))) + ((-11.70)*(tanh(40.00 * (x - 0.80)))) + ((-14.18)*(cos(3.00 * pi * x)))` | Candidate with a rational bump, a localized step, and a higher frequency Fourier term to capture different spatial features. |

### Iteration 44 — `no_improvement`

- feedback: prompt prev MSE `7.5697e+00`, 직전 선택 MSE `7.5697e+00`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `1.4621e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `1.4705e+01`, NMSE `3.2641e-01`, corr `8.6432e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 1.4621e+01 | +0.0000e+00 | +7.0509e+00 | 3.2641e-01 | 8.6432e-01 | polynomial,tanh/step | `((-16.11)*(x**2)) + ((-2.49)*(tanh(20.00*(x - 0.50))))` | Polynomial and smooth step combination |
| 2 |  | 2.4401e+01 | +9.7804e+00 | +1.6831e+01 | 5.4493e-01 | 8.0139e-01 | gaussian/exp,tanh/step | `((-10.58)*(exp(-((x - 0.70) / 0.10)**2))) + ((-6.07)*(tanh(10.00*(x - 0.30))))` | Localized Gaussian and smooth step combination |
| 3 |  | 2.6946e+01 | +1.2325e+01 | +1.9376e+01 | 6.0142e-01 | 7.0349e-01 | gaussian/exp,polynomial | `((-21.45)*(x**3)) + ((0.38)*(exp(-((x - 0.20) / 0.15)**2)))` | Higher order polynomial and localized Gaussian |

### Iteration 45 — `no_improvement`

- feedback: prompt prev MSE `1.4621e+01`, 직전 선택 MSE `1.4621e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `1.4621e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `1.4705e+01`, NMSE `3.2641e-01`, corr `8.6432e-01`
- note: 직전/전역 best 대비 개선 없음.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 1.4621e+01 | +0.0000e+00 | +0.0000e+00 | 3.2641e-01 | 8.6432e-01 | polynomial,tanh/step | `((-2.49)*(tanh(20.00*(x - 0.50)))) + ((-16.11)*(x**2))` | Combine a smooth step with a polynomial to capture diverse effects. |
| 2 |  | 4.0340e+01 | +2.5719e+01 | +2.5719e+01 | 9.0395e-01 | 8.1324e-01 | gaussian/exp,trig | `((-10.75)*(exp(-((x - 0.50)/0.10)**2))) + ((8.44)*(sin(2.00*pi*x)))` | A localized Gaussian combined with a higher-frequency sine wave. |
| 3 |  | 1.6609e+01 | +1.9880e+00 | +1.9880e+00 | 3.6554e-01 | 8.2073e-01 | rational | `((0.41)*(1.00/(1.00 + 100.00*(x - 0.50)**2))) + ((-15.14)*(x))` | A rational bump combined with a simple linear term. |

### Iteration 46 — `no_improvement,underfilled_candidates`

- feedback: prompt prev MSE `1.4621e+01`, 직전 선택 MSE `1.4621e+01`
- raw/eval: parse_ok `True`, valid_pair_count `1`, raw candidates `1`, evaluated `1`
- selected: candidate `1`, current min MSE `5.8455e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `5.8537e+01`, NMSE `1.2994e+00`, corr `9.5749e-02`
- note: 직전/전역 best 대비 개선 없음. 요청한 3개 중 평가 가능한 후보가 1개뿐이라 탐색 예산이 줄어듦. 선택식에 step/tanh 계열이 없어 정답 family와 구조적으로 멀어짐.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 5.8455e+01 | +0.0000e+00 | +4.3835e+01 | 1.2994e+00 | 9.5749e-02 | rational | `((-12.09)*(1.00/(1.00 + 50.00*(x - 0.50)**2)))` | smooth_step_combo, GSTEP, SMIX |

### Iteration 47 — `local_improvement_only`

- feedback: prompt prev MSE `5.8455e+01`, 직전 선택 MSE `5.8455e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `3`, current min MSE `3.2946e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `3.2708e+01`, NMSE `7.2603e-01`, corr `7.5281e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 4.7869e+01 | +1.4923e+01 | -1.0586e+01 | 1.0602e+00 | 9.7751e-01 | tanh/step | `((-6.70)*(tanh(50.00*(x - 0.50))))` | The previous attempt used a rational bump. This attempt uses a tanh step function, which is a smooth step, aligning with the 'smooth_step_combo' hint and providing a different loca |
| 2 |  | 7.6335e+01 | +4.3390e+01 | +1.7880e+01 | 1.6944e+00 | 7.2237e-02 | gaussian/exp | `((-10.75)*(exp(-((x - 0.50)/0.10)**2)))` | This candidate uses a Gaussian bump, another localized shape from the 'smooth_step_combo' hint, offering a different profile than the previous rational bump or the tanh step. |
| 3 | Y | 3.2946e+01 | +0.0000e+00 | -2.5510e+01 | 7.2603e-01 | 7.5281e-01 | tanh/step,trig | `((-4.20)*(cos(2.00*pi*x))) + ((-8.90)*(tanh(20.00*(x - 0.30))))` | This candidate combines a global cosine term with a localized tanh step, exploring a mix of shapes as suggested by the 'diverse' requirement and 'smooth_step_combo' hint. |

### Iteration 48 — `local_improvement_only`

- feedback: prompt prev MSE `3.2946e+01`, 직전 선택 MSE `3.2946e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `2`, current min MSE `1.5078e+01`, best-so-far `2.7767e+00`
- selected f 직접 비교: MSE `1.5199e+01`, NMSE `3.3738e-01`, corr `8.1499e-01`
- note: 직전 시행보다는 나아졌지만 기존 전역 best를 넘지 못함.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 |  | 4.0178e+01 | +2.5099e+01 | +7.2322e+00 | 8.9675e-01 | 6.7361e-01 | gaussian/exp,tanh/step,trig | `((-7.05)*(tanh(25.00 * (x - 0.30)))) + ((1.54)*(cos(4.00 * pi * x))) + ((-2.37)*(exp(-((x - 0.50) / 0.10)**2)))` | This candidate combines a localized smooth step, a high-frequency cosine, and a localized Gaussian bump to capture diverse spatial features. |
| 2 | Y | 1.5078e+01 | +0.0000e+00 | -1.7867e+01 | 3.3738e-01 | 8.1499e-01 | polynomial,tanh/step,trig | `((1.16)*(tanh(20.00 * (x - 0.70)))) + ((1.83)*(sin(3.00 * pi * x))) + ((-20.73)*(x**2))` | This candidate uses a shifted smooth step, a different frequency sine, and a quadratic polynomial to explore varied spatial profiles. |
| 3 |  | 2.5694e+01 | +1.0615e+01 | -7.2518e+00 | 5.8456e-01 | 8.8114e-01 | gaussian/exp,tanh/step,trig | `((-10.12)*(tanh(30.00 * (x - 0.50)))) + ((2.12)*(cos(2.00 * pi * x))) + ((-15.00)*(exp(-((x - 0.20) / 0.15)**2) * sin(2.00 * pi * x)))` | This candidate features a centered smooth step, a global cosine, and a localized modulated Gaussian-sine product, offering a rich combination of shapes. |

### Iteration 49 — `global_best_update`

- feedback: prompt prev MSE `1.5078e+01`, 직전 선택 MSE `1.5078e+01`
- raw/eval: parse_ok `True`, valid_pair_count `3`, raw candidates `3`, evaluated `3`
- selected: candidate `1`, current min MSE `1.6771e+00`, best-so-far `1.6771e+00`
- selected f 직접 비교: MSE `1.6795e+00`, NMSE `3.7279e-02`, corr `9.8124e-01`
- note: 이 시행에서 전역 best가 갱신됨. step 정답을 직접 맞추기보다 tanh+rational surrogate로 보정하는 경향.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 1.6771e+00 | +0.0000e+00 | -1.3401e+01 | 3.7279e-02 | 9.8124e-01 | rational,tanh/step,trig | `((-10.61)*(tanh(20.00 * (x - 0.50)))) + ((-0.01)*(sin(4.00 * pi * x))) + ((-12.09)*(1.00/(1.00 + 10.00*(x - 0.20)**2)))` | Mixed shapes: tanh step, higher frequency sin, and a rational bump to capture diverse spatial features. |
| 2 |  | 5.4419e+01 | +5.2742e+01 | +3.9341e+01 | 1.2015e+00 | 4.8892e-01 | gaussian/exp,trig | `((-16.14)*(exp(-((x - 0.50)/0.10)**2))) + ((-4.21)*(cos(2.00 * pi * x))) + ((-89.53)*((x - 0.50)**3))` | Diverse set with a localized Gaussian, a global cosine, and a localized cubic polynomial. |
| 3 |  | 1.7421e+01 | +1.5744e+01 | +2.3423e+00 | 3.8697e-01 | 7.8682e-01 | polynomial,tanh/step,trig | `((-1.49)*(tanh(15.00 * (x - 0.20)))) + ((0.22)*(sin(5.00 * pi * x))) + ((-16.82)*(x**2))` | Combination of shifted tanh, a higher frequency sine wave, and a simple quadratic polynomial. |

### Iteration 50 — `no_improvement,exact_repeat,underfilled_candidates`

- feedback: prompt prev MSE `1.6771e+00`, 직전 선택 MSE `1.6771e+00`
- raw/eval: parse_ok `True`, valid_pair_count `1`, raw candidates `1`, evaluated `1`
- selected: candidate `1`, current min MSE `1.6771e+00`, best-so-far `1.6771e+00`
- selected f 직접 비교: MSE `1.6795e+00`, NMSE `3.7279e-02`, corr `9.8124e-01`
- note: 직전/전역 best 대비 개선 없음. 선택식이 직전 시행과 정확히 반복됨. 요청한 3개 중 평가 가능한 후보가 1개뿐이라 탐색 예산이 줄어듦. step 정답을 직접 맞추기보다 tanh+rational surrogate로 보정하는 경향.

| cand | selected | x0_t MSE | Δ iter-best | Δ prev iter | f NMSE | f corr | classes | proposal f | reasoning |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Y | 1.6771e+00 | +0.0000e+00 | +0.0000e+00 | 3.7279e-02 | 9.8124e-01 | rational,tanh/step,trig | `((-10.61)*(tanh(20.00 * (x - 0.50)))) + ((-0.01)*(sin(4.00 * pi * x))) + ((-12.09)*(1.00/(1.00 + 10.00*(x - 0.20)**2)))` | This combination incorporates smooth step, sinusoidal, and rational bump shapes, aligning with the 'smooth_step_combo' family and promoting shape diversity (SMIX). |

## 이 50회 로그에서 직접 보이는 실패 패턴

1. **feedback 숫자 오류는 아님** — iteration 2-50에서 prompt prev MSE와 직전 선택 MSE 불일치가 0개입니다.
2. **탐색 예산 손실이 있음** — 150개 slot 중 134개만 평가됐습니다. 16개 slot이 schema/validation/중복 key/raw 형식 문제 등으로 사라졌습니다.
3. **개선은 6회뿐** — 전역 best 갱신은 1, 2, 7, 20, 21, 49회뿐입니다. 특히 22-48은 27회 연속 정체입니다.
4. **수식 심볼은 계속 빗나감** — 정답은 logistic step 2개인데, 반복적으로 gaussian/trig/polynomial/rational이 섞입니다.
5. **최종 best도 정답 심볼이 아님** — iteration 49/50은 tanh + 거의 0인 sin + rational입니다. rational이 두 번째 logistic step을 직접 맞춘 게 아니라 전체 곡률을 보정합니다.

## 산출물

- 이 상세 MD: `007_HEAT_LLM_SINGLE_CASE_50_ITERATION_DETAILS_HSTRICTV3D_GSTEPSMIX_0071.md`
- 후보별 상세 CSV: `HSTRICTV3D_GSTEPSMIX_0071_candidate_details.csv`
- 후보별 상세 JSON: `HSTRICTV3D_GSTEPSMIX_0071_candidate_details.json`
- iteration 요약 CSV/JSON: `HSTRICTV3D_GSTEPSMIX_0071_trajectory.csv`, `HSTRICTV3D_GSTEPSMIX_0071_trajectory.json`
- 요약 JSON: `HSTRICTV3D_GSTEPSMIX_0071_summary.json`
