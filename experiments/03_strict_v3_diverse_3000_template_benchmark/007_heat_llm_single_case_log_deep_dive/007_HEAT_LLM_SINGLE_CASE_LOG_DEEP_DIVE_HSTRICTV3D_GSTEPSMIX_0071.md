# 007 Single-case LLM log deep dive — HSTRICTV3D_GSTEPSMIX_0071

이 문서는 여러 케이스 평균이 아니라 한 케이스의 50회 LLM iterative-SR 로그를 깊게 본 결과입니다.
대상은 `HSTRICTV3D_GSTEPSMIX_0071` 하나입니다.

## 결론 먼저

원인은 API/key 실패나 로그 feedback 숫자 오류가 아닙니다. 이 케이스에서는 feedback MSE가 실제 직전 선택 후보 MSE와 모두 일치했습니다.
실패의 핵심은 `feedback이 너무 약하고`, `heat PDE forward solve가 f 차이를 강하게 smoothing하며`, `LLM search가 center/sharpness 같은 내부 symbolic parameter를 연속 최적화하지 못한다`는 점입니다.
그래서 PDE 출력 `u` 기준 NMSE는 낮지만, f 수식의 두 번째 step 심볼/파라미터는 못 맞췄습니다.

## 대상 케이스와 정답/제안

- case: `HSTRICTV3D_GSTEPSMIX_0071`
- family: `smooth_step_combo` / token `GSTEPSMIX`
- 정답 f: `(19.31)*(-1.15*(1.00/(1.00 + exp(-44.77*(x - 0.52)))) + 0.51*(1.00/(1.00 + exp(-38.42*(x - 0.61)))))`
- LLM best f: `((-10.61)*(tanh(20.00 * (x - 0.50)))) + ((-0.01)*(sin(4.00 * pi * x))) + ((-12.09)*(1.00/(1.00 + 10.00*(x - 0.20)**2)))`
- symbol status: `symbols_present_params_miss`
- matched atoms: `step(center=0.52462753,sharpness=44.765202) -> step(center=0.5,sharpness=40.0)`
- missing atoms: `step(center=0.61491542,sharpness=38.422173)`
- extra proposal atoms: `trig(fn=sin,k=4.0,phase=0.0) ; rational(width=10.0,center=0.2)`

해석: 정답은 가까운 위치의 hard logistic step 두 개입니다. 첫 step은 대략 맞췄지만, 두 번째 step은 explicit step으로 못 찾고 broad rational term으로 수치 보정했습니다.

## NMSE/MSE가 실제로 어땠나

- final report best iteration: `49` / `50`
- f-target MSE score `x0_t`: `1.6771e+00`
- forward-solve OOD NMSE, whole grid: `1.5440e-03`
- forward-solve OOD NMSE, final t: `7.1347e-04`
- 직접 계산한 final f-vs-true MSE: `1.6795e+00`
- 직접 계산한 final f-vs-true NMSE: `3.7279e-02`
- 직접 계산한 final f-vs-true corr: `9.8124e-01`
- 직접 계산한 max |f_hat - f_true|: `3.7572e+00`

중요: `u` 기준 OOD NMSE `1.5440e-03`은 좋아 보이지만, f 자체 NMSE는 `3.7279e-02`입니다. heat equation의 smoothing 때문에 f의 구조적 오차가 u에서는 더 작게 보입니다.

## 50회 trajectory 요약

- global best가 갱신된 iteration: `[1, 2, 7, 20, 21, 49]`
- 개선 횟수: `6` / `50`
- 개선 없는 긴 구간: `[(3, 6, 4), (8, 19, 12), (22, 48, 27), (50, 50, 1)]`
- raw response count: `50`
- intended candidate slots: `150` (= 50회 × 3개)
- evaluated candidates: `134`
- lost candidate slots: `16`
- raw parse failures: `0`
- raw validation failures: `2`
- valid pair count 분포: `{1: 7, 2: 2, 3: 41}`
- prompt previous-MSE mismatch count: `0`
- 50회 전체 상세 로그 분석: `007_HEAT_LLM_SINGLE_CASE_50_ITERATION_DETAILS_HSTRICTV3D_GSTEPSMIX_0071.md`

| iter | current min MSE | best-so-far MSE | selected classes | f NMSE vs true | f corr vs true | proposal summary |
| ---: | ---: | ---: | --- | ---: | ---: | --- |
| 1 | 1.6557e+01 | 1.6557e+01 | rational,trig | 3.7336e-01 | 7.9373e-01 | `((0.06)*(sin(3.00*pi*x))) + ((-18.41)*(1.00/(1.00 + 50.00*(x - 0.70)**2)))` |
| 2 | 3.6117e+00 | 3.6117e+00 | gaussian/exp,polynomial,tanh/step,trig | 8.3286e-02 | 9.5978e-01 | `((-6.32)*(tanh(60.00*(x - 0.50)))) + ((-3.35)*(exp(-((x - 0.20)/0.15)**2))) + ((-6.59)*(sin(pi*x))) + ((-5.59)*(x**3))` |
| 7 | 3.5852e+00 | 3.5852e+00 | gaussian/exp,polynomial,tanh/step,trig | 8.1863e-02 | 9.5821e-01 | `((10.70)*(x**2)) + ((-22.11)*(exp(-((x - 0.10)/0.20)**2))) + ((10.90)*(tanh(10.00*(x - 0.70)))) + ((33.31)*(cos(pi*x)))` |
| 20 | 3.2533e+00 | 3.2533e+00 | gaussian/exp,polynomial,tanh/step,trig | 7.1634e-02 | 9.6405e-01 | `((-1.72)*(tanh(50.00*(x - 0.20)) - tanh(50.00*(x - 0.80)))) + ((24.98)*(exp(-((x - 0.50)/0.20)**2)*cos(pi*x))) + ((-13.66)*(x**2))` |
| 21 | 2.7767e+00 | 2.7767e+00 | gaussian/exp,tanh/step,trig | 6.0963e-02 | 9.6912e-01 | `((-0.46)*(tanh(50.00*(x - 0.20)) - tanh(50.00*(x - 0.80)))) + ((25.98)*(exp(-((x - 0.50)/0.20)**2)*cos(pi*x))) + ((-12.54)*(x))` |
| 30 | 5.3838e+00 | 2.7767e+00 | polynomial,tanh/step,trig | 1.2167e-01 | 9.3720e-01 | `((5.36)*(tanh(30.00*(x - 0.70)))) + ((7.89)*(sin(2.00*pi*x))) + ((-18.52)*(x**3))` |
| 40 | 1.5625e+01 | 2.7767e+00 | gaussian/exp,polynomial,tanh/step,trig | 3.5063e-01 | 8.0962e-01 | `((1.04)*(tanh(25.00 * (x - 0.70)))) + ((8.58)*(exp(-((x - 0.80) / 0.10)**2) * cos(2.00 * pi * x))) + ((-21.45)*(x**2))` |
| 45 | 1.4621e+01 | 2.7767e+00 | polynomial,tanh/step | 3.2641e-01 | 8.6432e-01 | `((-2.49)*(tanh(20.00*(x - 0.50)))) + ((-16.11)*(x**2))` |
| 46 | 5.8455e+01 | 2.7767e+00 | rational | 1.2994e+00 | 9.5749e-02 | `((-12.09)*(1.00/(1.00 + 50.00*(x - 0.50)**2)))` |
| 47 | 3.2946e+01 | 2.7767e+00 | tanh/step,trig | 7.2603e-01 | 7.5281e-01 | `((-4.20)*(cos(2.00*pi*x))) + ((-8.90)*(tanh(20.00*(x - 0.30))))` |
| 48 | 1.5078e+01 | 2.7767e+00 | polynomial,tanh/step,trig | 3.3738e-01 | 8.1499e-01 | `((1.16)*(tanh(20.00 * (x - 0.70)))) + ((1.83)*(sin(3.00 * pi * x))) + ((-20.73)*(x**2))` |
| 49 | 1.6771e+00 | 1.6771e+00 | rational,tanh/step,trig | 3.7279e-02 | 9.8124e-01 | `((-10.61)*(tanh(20.00 * (x - 0.50)))) + ((-0.01)*(sin(4.00 * pi * x))) + ((-12.09)*(1.00/(1.00 + 10.00*(x - 0.20)**2)))` |
| 50 | 1.6771e+00 | 1.6771e+00 | rational,tanh/step,trig | 3.7279e-02 | 9.8124e-01 | `((-10.61)*(tanh(20.00 * (x - 0.50)))) + ((-0.01)*(sin(4.00 * pi * x))) + ((-12.09)*(1.00/(1.00 + 10.00*(x - 0.20)**2)))` |

## Top-MSE 후보들

| rank | iter | MSE | f NMSE | f corr | selected classes | proposal summary |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 49 | 1.6771e+00 | 3.7279e-02 | 9.8124e-01 | rational,tanh/step,trig | `((-10.61)*(tanh(20.00 * (x - 0.50)))) + ((-0.01)*(sin(4.00 * pi * x))) + ((-12.09)*(1.00/(1.00 + 10.00*(x - 0.20)**2)))` |
| 2 | 50 | 1.6771e+00 | 3.7279e-02 | 9.8124e-01 | rational,tanh/step,trig | `((-10.61)*(tanh(20.00 * (x - 0.50)))) + ((-0.01)*(sin(4.00 * pi * x))) + ((-12.09)*(1.00/(1.00 + 10.00*(x - 0.20)**2)))` |
| 3 | 21 | 2.7767e+00 | 6.0963e-02 | 9.6912e-01 | gaussian/exp,tanh/step,trig | `((-0.46)*(tanh(50.00*(x - 0.20)) - tanh(50.00*(x - 0.80)))) + ((25.98)*(exp(-((x - 0.50)/0.20)**2)*cos(pi*x))) + ((-12.54)*(x))` |
| 4 | 20 | 3.2533e+00 | 7.1634e-02 | 9.6405e-01 | gaussian/exp,polynomial,tanh/step,trig | `((-1.72)*(tanh(50.00*(x - 0.20)) - tanh(50.00*(x - 0.80)))) + ((24.98)*(exp(-((x - 0.50)/0.20)**2)*cos(pi*x))) + ((-13.66)*(x**2))` |
| 5 | 7 | 3.5852e+00 | 8.1863e-02 | 9.5821e-01 | gaussian/exp,polynomial,tanh/step,trig | `((10.70)*(x**2)) + ((-22.11)*(exp(-((x - 0.10)/0.20)**2))) + ((10.90)*(tanh(10.00*(x - 0.70)))) + ((33.31)*(cos(pi*x)))` |
| 6 | 2 | 3.6117e+00 | 8.3286e-02 | 9.5978e-01 | gaussian/exp,polynomial,tanh/step,trig | `((-6.32)*(tanh(60.00*(x - 0.50)))) + ((-3.35)*(exp(-((x - 0.20)/0.15)**2))) + ((-6.59)*(sin(pi*x))) + ((-5.59)*(x**3))` |
| 7 | 19 | 3.6739e+00 | 8.1324e-02 | 9.5862e-01 | polynomial,rational,trig | `((-11.94)*(1.00/(1.00 + 100.00*(x - 0.60)**2))) + ((2.25)*(cos(pi*x))) + ((-10.76)*(x**2))` |
| 8 | 34 | 4.3304e+00 | 1.0412e-01 | 9.5196e-01 | gaussian/exp,tanh/step,trig | `((-14.07)*(exp(-((x - 0.50) / 0.20)**2))) + ((-6.05)*(sin(3.00 * pi * x))) + ((-6.80)*(tanh(30.00 * (x - 0.50))))` |
| 9 | 35 | 4.3304e+00 | 1.0412e-01 | 9.5196e-01 | gaussian/exp,tanh/step,trig | `((-14.07)*(exp(-((x - 0.50) / 0.20)**2))) + ((-6.80)*(tanh(30.00 * (x - 0.50)))) + ((-6.05)*(sin(3.00 * pi * x)))` |
| 10 | 23 | 4.3607e+00 | 9.6321e-02 | 9.5530e-01 | gaussian/exp,tanh/step,trig | `((-17.80)*(exp(-((x - 0.50) / 0.20)**2))) + ((-7.60)*(cos(2.00 * pi * x))) + ((-6.70)*(tanh(50.00 * (x - 0.50))))` |
| 11 | 26 | 4.3899e+00 | 9.7504e-02 | 9.5313e-01 | gaussian/exp,polynomial,trig | `((-2.45)*(cos(3.00 * pi * x))) + ((-16.52)*(x**3)) + ((-8.43)*(exp(-((x - 0.60) / 0.20)**2)))` |
| 12 | 30 | 5.3838e+00 | 1.2167e-01 | 9.3720e-01 | polynomial,tanh/step,trig | `((5.36)*(tanh(30.00*(x - 0.70)))) + ((7.89)*(sin(2.00*pi*x))) + ((-18.52)*(x**3))` |

## Feedback 유효성 판단

- 숫자 자체는 유효했습니다. iteration 2-50의 prompt 안 `[Previous Attempt ... MSE]`가 직전 iteration의 selected MSE와 모두 일치했습니다.
- 하지만 feedback 내용은 scalar MSE 하나와 직전 수식뿐입니다. residual이 x의 어디에서 틀렸는지, center를 어느 방향으로 옮겨야 하는지, 두 step이 필요하다는 구조 정보는 없습니다.
- 특히 iteration 22-48은 27회 연속으로 global best를 못 갱신했습니다. 마지막 best는 긴 정체 뒤 iteration 49에서 우연히 더 좋은 surrogate가 나온 형태입니다.
- 9개 iteration은 valid pair가 3개보다 적었습니다. parse failure는 없었지만 schema/list 형태나 strict validation 문제로 effective candidate budget이 150 slot에서 134 evaluated candidates로 줄었습니다.
- validation error iterations: `[{'iteration': 39, 'valid_pair_count': 2, 'validation_errors': ["'np.tanh(a * (x0 - 0.5))': name 'a' is not allowed"]}, {'iteration': 42, 'valid_pair_count': 2, 'validation_errors': ["'5*x0': top-level numeric fitted coefficient is not allowed"]}]`

## 왜 formula match가 실패했나

1. **목표함수 불일치**: search는 formula identity가 아니라 f-target MSE / PDE residual류 numeric score를 줄입니다. Numeric surrogate가 낮은 MSE를 만들면 정답 심볼이 아니어도 선택됩니다.
2. **heat smoothing**: forward-solve `u`에서는 f 차이가 diffusion으로 줄어듭니다. 그래서 final u-NMSE는 `1.5440e-03`인데, f 자체 NMSE는 `3.7279e-02`입니다.
3. **내부 파라미터가 최적화되지 않음**: optimizer는 `params[i]` 선형 계수만 fit합니다. `x0 - 0.5`, `20`, rational center/width 같은 내부 숫자는 LLM이 찍은 값 그대로입니다.
4. **center grid bias**: 후보 center가 0.50, 0.70, 0.30, 0.20 같은 round number에 몰렸습니다. 정답 두 번째 center 0.6149 근방은 충분히 세밀하게 탐색되지 않았습니다.
5. **shape-diverse prompt의 부작용**: `smooth_step_combo`인데도 trig/gaussian/polynomial/rational을 계속 섞었습니다. 평가된 134개 후보에서 trig 111, gaussian/exp 80, polynomial 48, rational 30 label이 나왔습니다.
6. **두 step의 식별 난이도**: 정답 두 step은 center가 0.5246과 0.6149로 가깝고, 두 번째 step은 첫 step보다 작고 반대 부호입니다. 한 개 tanh + broad rational로도 f shape/corr이 꽤 맞아버립니다.

## Component check: final surrogate가 어떻게 속였나

- tanh only f-NMSE: `1.3494e+00`, corr `9.7214e-01`
- tanh + rational f-NMSE: `3.7281e-02`, corr `9.8123e-01`
- tanh + sin f-NMSE: `1.3491e+00`, corr `9.7225e-01`

즉 final 성능은 거의 `tanh + rational`이 만든 것입니다. sin 계수는 거의 0이라 구조적으로 의미가 작습니다. rational term은 두 번째 logistic step을 맞춘 게 아니라, 전체 offset/curvature를 넓게 보정하는 surrogate입니다.

## 다음 실험 가설

- smooth_step_combo family에서는 candidate grammar를 `two logistic/sigmoid/tanh steps`로 제한하는 ablation을 돌려야 합니다.
- LLM이 center/sharpness를 찍고 끝내지 말고, center/sharpness까지 nonlinear optimize하거나 grid-refine해야 합니다.
- feedback에는 scalar MSE만 주지 말고 residual peak 위치, derivative peak 위치, best-so-far 구조, rejected low-score structures를 같이 줘야 합니다.
- scoring에 formula-prior penalty를 넣어야 합니다: smooth_step_combo 케이스에서 trig/rational/gaussian extra atoms를 낮은 우선순위로 두거나 sparsity/grammar penalty를 부여해야 합니다.
- forward `u` NMSE와 f-symbol match를 분리 보고해야 합니다. 이 케이스처럼 `u` NMSE가 좋아도 formula match는 실패할 수 있습니다.

## Evidence files

- final report: `/home/sum/Document/PDESR/experiments/03_strict_v3_diverse_3000_template_benchmark/006_heat_llm_top_effect_50/top10_50iter_key_env/iterative_sr/logs/HSTRICTV3D_GSTEPSMIX_0071/google_gemini-2.5-flash-lite/desc_de_20260610_150521/report/final_report.json`
- generated equations: `/home/sum/Document/PDESR/experiments/03_strict_v3_diverse_3000_template_benchmark/006_heat_llm_top_effect_50/top10_50iter_key_env/iterative_sr/logs/HSTRICTV3D_GSTEPSMIX_0071/google_gemini-2.5-flash-lite/desc_de_20260610_150521/report/generated_equations.json`
- result JSON: `/home/sum/Document/PDESR/experiments/03_strict_v3_diverse_3000_template_benchmark/006_heat_llm_top_effect_50/top10_50iter_key_env/iterative_sr/results/HSTRICTV3D_GSTEPSMIX_0071.json`
- trajectory CSV: `HSTRICTV3D_GSTEPSMIX_0071_trajectory.csv`
- trajectory JSON: `HSTRICTV3D_GSTEPSMIX_0071_trajectory.json`
- full 50-iteration detail MD: `007_HEAT_LLM_SINGLE_CASE_50_ITERATION_DETAILS_HSTRICTV3D_GSTEPSMIX_0071.md`
- candidate detail CSV: `HSTRICTV3D_GSTEPSMIX_0071_candidate_details.csv`
- candidate detail JSON: `HSTRICTV3D_GSTEPSMIX_0071_candidate_details.json`
- summary JSON: `HSTRICTV3D_GSTEPSMIX_0071_summary.json`
