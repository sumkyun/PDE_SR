# 006 Heat top-effect LLM 50-evolution symbolic result

이 문서는 `f≠0`과 `f=0` counterfactual 차이가 가장 큰 heat 케이스들을 실제 LLM iterative SR로 `evolution_num=50` 실행한 결과입니다.

- 숫자 표기: 수식 안 숫자는 표시용으로 소수 둘째 자리까지, 그 외 수치 지표는 scientific notation입니다.
- 핵심 판정: NMSE/correlation이 아니라 true `f`와 LLM best `f`의 primitive symbol class와 내부 파라미터가 맞는지입니다.
- amplitude 계수는 basis가 정확히 정렬된 경우가 아니면 비교가 무의미해서, 여기서는 Gaussian center/sigma, trig k/phase, step center/sharpness 같은 내부 symbolic parameter만 판정합니다.

## 요약

- 완료 row 수: `10`
- status counts: `{'symbol_or_parameter_miss': 6, 'symbols_present_params_miss': 4}`
- 모든 true symbol class 포함: `4` / `10`
- 모든 true atom parameter 매칭: `0` / `10`
- clean exact-ish match: `0` / `10`
- atom parameter recall = 1: `0` / `10`
- symbol class recall = 1: `4` / `10`

## 케이스별 결과

| rank | case | family | status | best iter | symbol recall | atom/param recall | missing symbols | supplementary OOD NMSE |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| 1 | `HSTRICTV3D_GENVFSLOC_0224` | localized_wave_packet | symbol_or_parameter_miss | 35 | 3.3333e-01 | 0.0000e+00 | polynomial,trig | 5.3327e-01 |
| 2 | `HSTRICTV3D_GPRODSEDGE_0033` | product_poly_fourier | symbol_or_parameter_miss | 28 | 3.3333e-01 | 0.0000e+00 | polynomial,sqrt | 5.3735e-01 |
| 3 | `HSTRICTV3D_GPOLYSMIX_0077` | poly_centered | symbols_present_params_miss | 25 | 1.0000e+00 | 0.0000e+00 | - | 2.1149e-02 |
| 4 | `HSTRICTV3D_GRATSGLOB_0075` | rational_mixture | symbols_present_params_miss | 50 | 1.0000e+00 | 0.0000e+00 | - | 3.1034e-03 |
| 5 | `HSTRICTV3D_GMSCLSLOC_0198` | multiscale_hybrid | symbols_present_params_miss | 8 | 1.0000e+00 | 0.0000e+00 | - | 3.2450e-01 |
| 6 | `HSTRICTV3D_GBNDSEDGE_0288` | boundary_layer | symbol_or_parameter_miss | 39 | 0.0000e+00 | 0.0000e+00 | boundary,trig | 2.4266e-01 |
| 7 | `HSTRICTV3D_GCOMPSMIX_0084` | nested_trig_modulation | symbol_or_parameter_miss | 4 | 0.0000e+00 | 0.0000e+00 | nested_trig,polynomial | 1.0204e-02 |
| 8 | `HSTRICTV3D_GSTEPSMIX_0071` | smooth_step_combo | symbols_present_params_miss | 49 | 1.0000e+00 | 5.0000e-01 | - | 1.5440e-03 |
| 9 | `HSTRICTV3D_GGAUSSLOC_0250` | gaussian_mixture | symbol_or_parameter_miss | 17 | 0.0000e+00 | 0.0000e+00 | gaussian | 5.8745e-02 |
| 10 | `HSTRICTV3D_GMSCLSOSC_0162` | multiscale_hybrid | symbol_or_parameter_miss | 50 | 5.0000e-01 | 2.0000e-01 | rational | 2.6276e-03 |

## 수식 비교

### 1. HSTRICTV3D_GENVFSLOC_0224 — localized_wave_packet

- status: `symbol_or_parameter_miss`
- best iteration: `35` / `50`
- symbol class recall / atom parameter recall: `3.3333e-01` / `0.0000e+00`
- missing symbol classes: `polynomial,trig`
- missing atoms: `trig(fn=sin,k=7.0,phase=0.0) ; gaussian(center=0.35500475,sigma=0.12671536) ; polynomial(center=0.35500475,power=2.0)`
- extra proposal atoms: `gaussian(center=0.2,sigma=0.1) ; step(center=0.4,sharpness=100.0) ; step(center=0.6,sharpness=100.0)`
- 정답 f: `(4403.18)*(1.27*exp(-((x - 0.36)/0.13)**2)*(x - 0.36)**2*sin(7.00*pi*x))`
- LLM best f: `((-7.52)*(tanh(50.00*(x - 0.40)))) + ((5.83)*(tanh(50.00*(x - 0.60)))) + ((-19.97)*(exp(-((x - 0.20) / 0.10)**2)))`

### 2. HSTRICTV3D_GPRODSEDGE_0033 — product_poly_fourier

- status: `symbol_or_parameter_miss`
- best iteration: `28` / `50`
- symbol class recall / atom parameter recall: `3.3333e-01` / `0.0000e+00`
- missing symbol classes: `polynomial,sqrt`
- missing atoms: `trig(fn=cos,k=5.0,phase=0.0) ; sqrt(kind=both) ; polynomial(center=0.5,power=4.0)`
- extra proposal atoms: `trig(fn=sin,k=2.0,phase=0.0) ; gaussian(center=0.5,sigma=0.1) ; step(center=0.5,sharpness=20.0)`
- 정답 f: `(1560.75)*((sqrt(x + 0.00)*sqrt(1.00 - x + 0.00))*(0.63*(x - 0.50)**4)*(-0.51*cos(5.00*pi*x)))`
- LLM best f: `((4.92)*(sin(2.00*pi*x))) + ((3.74)*(tanh(10.00*(x - 0.50)))) + ((-0.00)*(exp(-((x - 0.50)/0.10)**2)))`

### 3. HSTRICTV3D_GPOLYSMIX_0077 — poly_centered

- status: `symbols_present_params_miss`
- best iteration: `25` / `50`
- symbol class recall / atom parameter recall: `1.0000e+00` / `0.0000e+00`
- missing symbol classes: `-`
- missing atoms: `polynomial(center=0.5,power=2.0) ; polynomial(center=0.5,power=4.0) ; polynomial(center=0.5,power=5.0) ; polynomial(center=0.5,power=1.0)`
- extra proposal atoms: `gaussian(center=0.5,sigma=0.2) ; rational(width=50.0,center=0.8) ; polynomial(center=0.0,power=3.0)`
- 정답 f: `(351.03)*((x*(1.00 - x))*(0.36*(x - 0.50) + 1.01*(x - 0.50)**2 + 0.95*(x - 0.50)**4 + 1.06*(x - 0.50)**5))`
- LLM best f: `((-2.95)*(sin(pi * x) * exp(-((x - 0.50)/0.20)**2))) + ((0.93)*(x**3)) + ((12.68)*(1.00 / (1.00 + 50.00 * (x - 0.80)**2)))`

### 4. HSTRICTV3D_GRATSGLOB_0075 — rational_mixture

- status: `symbols_present_params_miss`
- best iteration: `50` / `50`
- symbol class recall / atom parameter recall: `1.0000e+00` / `0.0000e+00`
- missing symbol classes: `-`
- missing atoms: `rational(width=93.050409,center=0.6219021) ; rational(width=41.406489,center=0.44171716) ; rational(width=7.4552464,center=0.32273785) ; rational(width=12.994157,center=0.69756595)`
- extra proposal atoms: `trig(fn=sin,k=2.0,phase=0.0) ; rational(width=10.0,center=0.5) ; polynomial(center=0.8,power=2.0)`
- 정답 f: `(4.50)*(0.78/(1.00 + 93.05*(x - 0.62)**2) + 1.29/(1.00 + 41.41*(x - 0.44)**2) + 2.16/(1.00 + 7.46*(x - 0.32)**2) - 1.20/(1.00 + 12.99*(x - 0.70)**2))`
- LLM best f: `((11.87)*(1.00/(1.00 + 10.00 * (x - 0.50)**2))) + ((3.37)*(sin(2.00 * pi * x))) + ((-2.74)*(exp(-((x - 0.80)**2) / 0.05)))`

### 5. HSTRICTV3D_GMSCLSLOC_0198 — multiscale_hybrid

- status: `symbols_present_params_miss`
- best iteration: `8` / `50`
- symbol class recall / atom parameter recall: `1.0000e+00` / `0.0000e+00`
- missing symbol classes: `-`
- missing atoms: `trig(fn=sin,k=2.0,phase=0.0) ; trig(fn=cos,k=10.0,phase=0.0) ; rational(width=52.874603,center=0.062918337)`
- extra proposal atoms: `trig(fn=sin,k=5.0,phase=0.0) ; gaussian(center=0.1,sigma=0.1) ; rational(width=5.0,center=0.9) ; step(center=0.5,sharpness=40.0)`
- 정답 f: `(23.62)*((0.33*sin(2.00*pi*x)) + (-1.25/(1.00 + 52.87*(x - 0.06)**2)*cos(10.00*pi*x)))`
- LLM best f: `((-3.06)*(tanh(20.00*(x - 0.50)))) + ((18.77)*(exp(-((x - 0.10)/0.10)**2) * sin(5.00*pi*x))) + ((-2.14)*(1.00/(1.00 + 5.00*(x - 0.90)**2)))`

### 6. HSTRICTV3D_GBNDSEDGE_0288 — boundary_layer

- status: `symbol_or_parameter_miss`
- best iteration: `39` / `50`
- symbol class recall / atom parameter recall: `0.0000e+00` / `0.0000e+00`
- missing symbol classes: `boundary,trig`
- missing atoms: `trig(fn=cos,k=2.0,phase=0.0) ; boundary(side=right,sigma=0.054893282)`
- extra proposal atoms: `polynomial(center=0.5,power=2.0) ; polynomial(center=0.0,power=2.0) ; polynomial(center=0.0,power=3.0)`
- 정답 f: `(36.75)*(2.08*exp(-((1.00 - x)/0.05)**2)*cos(2.00*pi*x))`
- LLM best f: `((-281.49)*(x**2)) + ((329.86)*(x**3)) + ((28.71)*(exp(-10.00*(x - 0.50)**2)))`

### 7. HSTRICTV3D_GCOMPSMIX_0084 — nested_trig_modulation

- status: `symbol_or_parameter_miss`
- best iteration: `4` / `50`
- symbol class recall / atom parameter recall: `0.0000e+00` / `0.0000e+00`
- missing symbol classes: `nested_trig,polynomial`
- missing atoms: `nested_trig(outer_fn=sin,outer_k=6.0,inner_amp=0.3125208,inner_fn=cos,inner_k=5.0) ; polynomial(center=0.5,power=2.0)`
- extra proposal atoms: `trig(fn=sin,k=2.0,phase=0.0) ; gaussian(center=0.25,sigma=0.1) ; gaussian(center=0.75,sigma=0.1)`
- 정답 f: `(9.98)*((-1.92*sin(6.00*pi*x + 0.31*cos(5.00*pi*x))) + 0.53*(x - 0.50)**2)`
- LLM best f: `((60.62)*(exp(-((x - 0.25)/0.10)**2))) + ((-59.62)*(exp(-((x - 0.75)/0.10)**2))) + ((-36.09)*(sin(2.00*pi*x))) + ((-5.86)*(cos(pi*x)))`

### 8. HSTRICTV3D_GSTEPSMIX_0071 — smooth_step_combo

- status: `symbols_present_params_miss`
- best iteration: `49` / `50`
- symbol class recall / atom parameter recall: `1.0000e+00` / `5.0000e-01`
- missing symbol classes: `-`
- missing atoms: `step(center=0.61491542,sharpness=38.422173)`
- extra proposal atoms: `trig(fn=sin,k=4.0,phase=0.0) ; rational(width=10.0,center=0.2)`
- 정답 f: `(19.31)*(-1.15*(1.00/(1.00 + exp(-44.77*(x - 0.52)))) + 0.51*(1.00/(1.00 + exp(-38.42*(x - 0.61)))))`
- LLM best f: `((-10.61)*(tanh(20.00 * (x - 0.50)))) + ((-0.01)*(sin(4.00 * pi * x))) + ((-12.09)*(1.00/(1.00 + 10.00*(x - 0.20)**2)))`

### 9. HSTRICTV3D_GGAUSSLOC_0250 — gaussian_mixture

- status: `symbol_or_parameter_miss`
- best iteration: `17` / `50`
- symbol class recall / atom parameter recall: `0.0000e+00` / `0.0000e+00`
- missing symbol classes: `gaussian`
- missing atoms: `gaussian(center=0.89637664,sigma=0.1224428)`
- extra proposal atoms: `trig(fn=sin,k=4.0,phase=0.0) ; polynomial(center=0.4,power=2.0) ; polynomial(center=0.0,power=3.0)`
- 정답 f: `(47.33)*(-1.24*exp(-((x - 0.90)/0.12)**2))`
- LLM best f: `((14.40)*(exp(-((x - 0.40)**2) / 0.01))) + ((10.37)*(sin(4.00 * pi * x))) + ((-50.52)*(x**3))`

### 10. HSTRICTV3D_GMSCLSOSC_0162 — multiscale_hybrid

- status: `symbol_or_parameter_miss`
- best iteration: `50` / `50`
- symbol class recall / atom parameter recall: `5.0000e-01` / `2.0000e-01`
- missing symbol classes: `rational`
- missing atoms: `trig(fn=sin,k=1.0,phase=0.0) ; trig(fn=sin,k=2.0,phase=0.0) ; trig(fn=cos,k=16.0,phase=0.0) ; rational(width=90.516311,center=0.55851254)`
- extra proposal atoms: `polynomial(center=0.3,power=2.0) ; polynomial(center=0.7,power=2.0)`
- 정답 f: `(5.16)*((1.11*sin(1.00*pi*x) + 0.55*sin(2.00*pi*x) + 0.90*sin(3.00*pi*x)) + (-0.91/(1.00 + 90.52*(x - 0.56)**2)*cos(16.00*pi*x)))`
- LLM best f: `((7.89)*(exp(-25.00 * (x - 0.30)**2))) + ((3.60)*(sin(3.00 * pi * x))) + ((2.25)*(1.00 / (1.00 + 20.00 * (x - 0.70)**2)))`

## Row-level files

- `heat_llm_top_effect_50_symbol_rows.json`
- `heat_llm_top_effect_50_symbol_rows.csv`
- `heat_llm_top_effect_50_summary.json`
