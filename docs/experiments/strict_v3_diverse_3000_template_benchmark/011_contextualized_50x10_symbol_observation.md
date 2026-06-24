# 10-case contextualized RHS prompt observation

- Run: `strict_v3_contextualized_50x10_20260611T082810Z`
- Rows: `results/experiments/strict_v3_diverse_3000_template_benchmark/010_rhs_prompt_live_runs/strict_v3_contextualized_50x10_20260611T082810Z/iterative_sr/rows.json`
- 설정: 10개 heat benchmark, 각 50 evolution, sampler 후보 3개, max params 12, DE+BFGS enabled. 최종 best 기준 optimizer는 7개가 DE+BFGS, 3개가 BFGS였다.
- Prompt 누출 검사: 1,273개 sampler prompt 검사에서 leakage/pollution marker 0건.
- 해석 기준: `f`의 정답 symbolic skeleton과 최종 best `f`의 skeleton을 비교했다. MSE/NMSE가 낮아도 심볼 구조가 다르면 불일치로 본다.

## 요약

- **정확한 formula/skeleton match: 0/10.**
- **부분 일치: 4/10** 정도다. 다항식 envelope, boundary localization, Gaussian 위치처럼 일부 현상만 잡은 경우다.
- 가장 중요한 관찰은 **숫자 loss가 낮아도 심볼은 거의 안 맞는다**는 점이다. 특히 PDE forward map이 smoothing이라, 서로 다른 `f`가 비슷한 solution loss를 만들 수 있다.
- LLM은 정답 family를 prompt로 받지 않았는데도, 전반적으로 `exp` bump / polynomial / low-frequency sine dictionary로 회귀하는 편향이 강했다.
- 실패 모드도 크다: 총 raw response 835개 중 parse failure 389개, validation failure 846개가 누적됐다. 실제로 후보 3개를 안정적으로 반환하지 못하는 문제가 계속 있다.

## Case table

| case | target family | best f MSE | best iter | target skeleton | found skeleton | 판정 | raw/parse/valid fail |
|---|---:|---:|---:|---|---|---|---:|
| `HSTRICTV3D_GPRODSEDGE_0033` | product_poly_fourier | 3.1103e-01 | 26 | `{envelope:sqrt,family:product_poly_fourier,powers:[4],terms:[[cos,5]]}` | sin, exp/Gaussian, tanh, polynomial | 불일치 | 155/127/258 |
| `HSTRICTV3D_GPOLYSMIX_0077` | poly_centered | 8.0442e-05 | 46 | `{envelope:x1mx,family:poly_centered,powers:[1,2,4,5]}` | sin, cos, exp/Gaussian, polynomial | 부분 일치 | 58/8/15 |
| `HSTRICTV3D_GMSCLSLOC_0198` | multiscale_hybrid | 3.6175e+01 | 43 | `{component:rational,family:multiscale_hybrid,high_k:10,local_band:0,low_terms:[[sin,2]]}` | sin, exp/Gaussian, polynomial | 부분/불일치 | 100/56/108 |
| `HSTRICTV3D_GBNDSEDGE_0288` | boundary_layer | 3.4409e-01 | 42 | `{carrier:cos,family:boundary_layer,k:2,side:right,width:narrow}` | exp/Gaussian, logistic/rational, polynomial | 부분 일치 | 69/20/36 |
| `HSTRICTV3D_GRATSGLOB_0075` | rational_mixture | 7.8733e-02 | 49 | `{bands:[6,4,3,7],family:rational_mixture,signed:true,widths:[sharp,mid,soft,soft]}` | sin, exp/Gaussian, polynomial | 불일치 | 95/53/115 |
| `HSTRICTV3D_GCOMPSMIX_0084` | nested_trig_modulation | 8.9991e-01 | 32 | `{family:nested_trig_modulation,inner:cos,k:6,m:5,outer:sin,with_poly:true}` | sin, tanh, polynomial | 불일치 | 58/8/14 |
| `HSTRICTV3D_GSTEPSGLOB_0139` | smooth_step_combo | 6.4115e-01 | 38 | `{bands:[1,3,5,6],family:smooth_step_combo,mode:step_sum,sharpness:[hard,hard,soft,hard]}` | sin, cos, polynomial | 불일치 | 58/9/18 |
| `HSTRICTV3D_GGAUSSLOC_0250` | gaussian_mixture | 4.5523e-01 | 49 | `{bands:[9],family:gaussian_mixture,widths:[mid],with_poly:false}` | sin, exp/Gaussian, polynomial | 부분 일치 | 56/6/10 |
| `HSTRICTV3D_GFOURSMIX_0290` | fourier_combo | 3.7471e+00 | 49 | `{family:fourier_combo,phase:none,terms:[[cos,3],[cos,11],[sin,5]]}` | sin, exp/Gaussian, polynomial | 불일치 | 57/7/17 |
| `HSTRICTV3D_GSQRTSMIX_0193` | sqrt_boundary_mix | 2.9310e-03 | 50 | `{carrier:sin,family:sqrt_boundary_mix,k:2,terms:[sqrtx,sqrt_poly]}` | sin, exp/Gaussian, tanh, polynomial | 불일치 | 129/95/255 |

## Per-case observations

### HSTRICTV3D_GPRODSEDGE_0033
- target family: `product_poly_fourier`
- target skeleton: `{"envelope":"sqrt","family":"product_poly_fourier","powers":[4],"terms":[["cos",5]]}`
- best f MSE: `3.1103e-01`, best iteration: `26`
- fitted g: `-0.12`; true g: `-0.12`
- best proposed f: `80.74*(x0*(1-x0)*np.sin(2*np.pi*x0)) + 4.08*np.tanh(20*(x0-0.50)) - 5.97*np.exp(-((x0-0.25)/0.10)**2) + 4.81*np.exp(-((x0-0.75)/0.10)**2) + 116.73*(x0**2) - 117.62*(x0**3) - 14.55*np.sin(np.pi*x0) + 4.56*np.sin(4*np.pi*x0)`
- structural judgement: **불일치** — 정답은 sqrt 경계 envelope × 중심 다항식 × cos(5πx) 곱 구조인데, 후보는 다항식/사인/탄젠트/가우시안 bump 조합이다.

### HSTRICTV3D_GPOLYSMIX_0077
- target family: `poly_centered`
- target skeleton: `{"envelope":"x1mx","family":"poly_centered","powers":[1,2,4,5]}`
- best f MSE: `8.0442e-05`, best iteration: `46`
- fitted g: `-1.81`; true g: `-1.81`
- best proposed f: `174.75*(x0**4*(1-x0)) + 33.20*(x0*(1-x0)**4) - 1.21*(np.sin(2*np.pi*x0)**2) - 0.10*(np.cos(2*np.pi*x0)**2) - 121.49*(x0**2*(1-x0)**2) + 0.84*(np.exp(-25*(x0-0.30)**2)) + 1.96*(np.exp(-25*(x0-0.70)**2)) + 13.76*(x0*(1-x0)**4 * np.exp(-25*(x0-0.70)**2))`
- structural judgement: **부분 일치** — 정답은 x(1-x) envelope가 붙은 중심 다항식이다. 후보도 다항식 envelope를 많이 쓰지만 centered powers 자체와 항 구성은 맞지 않고 사인/가우시안 잔차항이 섞였다.

### HSTRICTV3D_GMSCLSLOC_0198
- target family: `multiscale_hybrid`
- target skeleton: `{"component":"rational","family":"multiscale_hybrid","high_k":10,"local_band":0,"low_terms":[["sin",2]]}`
- best f MSE: `3.6175e+01`, best iteration: `43`
- fitted g: `0.90`; true g: `0.90`
- best proposed f: `53.91*(x0*(1-x0)*np.sin(2*np.pi*x0)) + 4.61*np.sin(4*np.pi*x0) + 0.48*np.sin(8*np.pi*x0) + 33.76*(np.exp(-(x0-0.10)**2/(0.01**2))) - 15.84*(np.exp(-(x0-0.20)**2/(0.05**2))) + 8.61*(np.exp(-(x0-0.30)**2/(0.02**2)))`
- structural judgement: **부분/불일치** — 저주파 sin(2πx)는 일부 잡았지만 핵심인 rational localizer × cos(10πx)는 못 잡고 사인+가우시안 bump로 대체했다.

### HSTRICTV3D_GBNDSEDGE_0288
- target family: `boundary_layer`
- target skeleton: `{"carrier":"cos","family":"boundary_layer","k":2,"side":"right","width":"narrow"}`
- best f MSE: `3.4409e-01`, best iteration: `42`
- fitted g: `-1.09`; true g: `-1.09`
- best proposed f: `-586.66*(x0**5 / (1 + np.exp(-40*(x0-0.85))))**2 + 7667.17*(x0**5 / (1 + np.exp(-40*(x0-0.85)))) - 10293.56*(x0**4 / (1 + np.exp(-40*(x0-0.85)))) + 3299.08*(x0**3 / (1 + np.exp(-40*(x0-0.85)))) + 2.68*np.exp(-100*(x0-0.85)**2)`
- structural judgement: **부분 일치** — 오른쪽 boundary localization은 잡았지만 정답의 exp boundary layer × cos(2πx) carrier는 logistic/polynomial/gaussian surrogate로 바뀌었다.

### HSTRICTV3D_GRATSGLOB_0075
- target family: `rational_mixture`
- target skeleton: `{"bands":[6,4,3,7],"family":"rational_mixture","signed":true,"widths":["sharp","mid","soft","soft"]}`
- best f MSE: `7.8733e-02`, best iteration: `49`
- fitted g: `1.48`; true g: `1.48`
- best proposed f: `43.79*(x0*(1-x0)*np.sin(np.pi*x0)) + 6.04*(np.exp(-((x0-0.05)/0.08)**2)) + 20.46*(x0*(1-x0)*np.sin(2*np.pi*x0)) + 1.94*np.exp(-((x0-0.15)/0.05)**2) + 1.31*(np.exp(-((x0-0.20)/0.05)**2))`
- structural judgement: **불일치** — 정답은 rational peak들의 합인데 후보는 sin과 gaussian bump들의 합이다.

### HSTRICTV3D_GCOMPSMIX_0084
- target family: `nested_trig_modulation`
- target skeleton: `{"family":"nested_trig_modulation","inner":"cos","k":6,"m":5,"outer":"sin","with_poly":true}`
- best f MSE: `8.9991e-01`, best iteration: `32`
- fitted g: `-1.33`; true g: `-1.33`
- best proposed f: `-86118.48*(x0*(1-x0)*np.sin(2*np.pi*x0)) + 5027.22*(x0*(1-x0)*np.sin(4*np.pi*x0)) + 166101.56*(x0**3*(1-x0)) - 166095.99*(x0*(1-x0)**3) + 31737.86*np.sin(2*np.pi*x0) - 2720.63*np.sin(4*np.pi*x0) - 34.65*np.tanh(20*(x0-0.50)) + 36.06*np.tanh(10*(x0-0.50))`
- structural judgement: **불일치** — 정답은 sin(6πx + a cos(5πx)) nested trig + quadratic인데 후보는 저주파 sin/다항식/tanh로만 맞췄다.

### HSTRICTV3D_GSTEPSGLOB_0139
- target family: `smooth_step_combo`
- target skeleton: `{"bands":[1,3,5,6],"family":"smooth_step_combo","mode":"step_sum","sharpness":["hard","hard","soft","hard"]}`
- best f MSE: `6.4115e-01`, best iteration: `38`
- fitted g: `0.61`; true g: `0.61`
- best proposed f: `-8.81*x0 - 36.77*x0*(1-x0) - 40.64*x0*(1-x0)*np.sin(2*np.pi*x0) - 73.41*x0*(1-x0)*np.cos(2*np.pi*x0) + 224.21*x0**3*(1-x0) + 1974.57*x0*(1-x0)**3 - 1873.48*x0*(1-x0)**4 - 1161.17*x0**2*(1-x0)**2`
- structural judgement: **불일치** — 정답은 logistic step들의 합인데 후보는 다항식 envelope와 sin/cos로 맞췄다.

### HSTRICTV3D_GGAUSSLOC_0250
- target family: `gaussian_mixture`
- target skeleton: `{"bands":[9],"family":"gaussian_mixture","widths":["mid"],"with_poly":false}`
- best f MSE: `4.5523e-01`, best iteration: `49`
- fitted g: `1.26`; true g: `1.26`
- best proposed f: `40.99*(np.sin(np.pi*x0)*np.exp(-50*(x0-0.80)**2)) - 28.85*(x0*np.exp(-50*(x0-0.80)**2)) + 36.39*(x0**4 * np.sin(4*np.pi*x0)) + 27.68*(x0**2 * np.sin(2*np.pi*x0)) + 4.17*(x0) - 25.70*(x0**3) - 2.16*(np.sin(2*np.pi*x0))`
- structural judgement: **부분 일치** — 정답은 단일 negative Gaussian bump near right boundary인데 후보는 비슷한 위치의 Gaussian을 일부 쓰지만 sin/polynomial 항이 주도한다.

### HSTRICTV3D_GFOURSMIX_0290
- target family: `fourier_combo`
- target skeleton: `{"family":"fourier_combo","phase":"none","terms":[["cos",3],["cos",11],["sin",5]]}`
- best f MSE: `3.7471e+00`, best iteration: `49`
- fitted g: `0.15`; true g: `0.15`
- best proposed f: `-327.40*(np.sin(4*np.pi*x0)*np.exp(-((x0-0.30)/0.20)**2)) + 71.72*(np.sin(2*np.pi*x0)*np.exp(-((x0-0.85)/0.10)**2)) - 1000.79*(np.sin(2*np.pi*x0)*np.exp(-((x0-0.75)/0.10)**2)) - 225.99*(np.exp(-((x0-0.15)/0.20)**2)) - 596.01*(np.exp(-((x0-0.40)/0.20)**2)) - 1157.56*(np.exp(-((x0-0.75)/0.10)**2)) + 187.53*(np.exp(-((x0-0.85)/0.10)**2)) + 940.67*(np.exp(-((x0-0.20)/0.15)**2)) - 65.84*(np.exp(-((x0-0.10)/0.07)**2)) - 464.95*(np.exp(-((x0-0.26)/0.15)**2)) + 594.40*(np.exp(-((x0-0.50)/0.20)**2)) - 170.92*(np.exp(-((x0-0.60)/0.10)**2))`
- structural judgement: **불일치** — 정답은 pure Fourier cos(3πx), cos(11πx), sin(5πx) 합인데 후보는 Gaussian bump dictionary와 일부 잘못된 사인 주파수다.

### HSTRICTV3D_GSQRTSMIX_0193
- target family: `sqrt_boundary_mix`
- target skeleton: `{"carrier":"sin","family":"sqrt_boundary_mix","k":2,"terms":["sqrtx","sqrt_poly"]}`
- best f MSE: `2.9310e-03`, best iteration: `50`
- fitted g: `0.90`; true g: `0.90`
- best proposed f: `2.59*(x0*(1-x0)) - 1.86*np.sin(10*x0) - 0.25*np.tanh(20*(x0-0.50)) + 0.67*np.exp(-((x0 - 0.60)**2 / (2*0.08**2))) - 0.03*np.exp(-((x0 - 0.25)**2 / (2*0.06**2))) - 1.62*np.exp(-((x0 - 0.50)**2 / (2*0.08**2))) - 6.34*np.exp(-((x0 - 0.65)**2 / (2*0.08**2))) - 11.12*np.exp(-((x0 - 0.80)**2 / (2*0.08**2))) - 5.37*np.exp(-((x0 - 0.90)**2 / (2*0.05**2))) - 1.53*np.exp(-((x0 - 0.95)**2 / (2*0.02**2))) - 0.34*np.exp(-((x0 - 0.97)**2 / (2*0.01**2))) - 0.27*np.exp(-((x0 - 0.98)**2 / (2*0.01**2)))`
- structural judgement: **불일치** — 정답은 sqrt(x) 계열 × sin(2πx)인데 후보는 x(1-x), sin(10x), tanh, Gaussian tail bumps다.

## 관찰 결론

1. PDE/BC/IC/g context를 넣어도, 현재 prompt+feedback만으로는 formula symbol recovery가 안정화되지 않았다.
2. `g`는 거의 모든 case에서 잘 맞았다. 다만 이건 scalar boundary constant라서 쉬운 축이고, `f` 심볼 복구와는 별개다.
3. 좋은 수치 예: `GPOLYSMIX_0077`, `GSQRTSMIX_0193`, `GRATSGLOB_0075`는 MSE가 작지만, 실제 skeleton은 다르다. 따라서 현재 metric만으로 “맞췄다”고 하면 안 된다.
4. 후보 3개 출력 contract가 불안정하다. parse/validation failure가 많아서 evolution 기회가 실제 50회보다 훨씬 비효율적으로 쓰인다.
5. 다음 개선은 optimizer보다 sampler contract와 feedback semantics 쪽이다: 후보 3개 보장/repair, primitive whitelist를 누출 없이 “사용 가능 문법”으로 명시, 그리고 feedback이 loss가 낮다는 이유로 surrogate를 강화하지 않게 해야 한다.
