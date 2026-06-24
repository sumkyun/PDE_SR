> **핵심 질문:** Heat Equation 실험에 사용된 초기 조건(Initial Condition)이 Robin 경계 조건을 만족하는지, 그리고 어떤 랜덤 세팅으로 생성되었는지 확인 후 공유하기

# Q1. Heat 초기조건 Robin BC 만족 여부 / 랜덤 세팅

작성일: 2026-06-18  
대상 case: `HSTRICTV3D_GSTEPSMIX_0071`

## 짧은 결론

**만족한다.** 실제 Heat 실험에 저장된 `t=0` 초기 상태는 discrete Robin residual 기준으로 양 끝 모두 오차가 `~1e-15`이다.

주의할 점은 두 단계가 있다는 것이다.

1. `random_ic_robin(...)`이 cosine mode 기반 랜덤 초기조건을 만든다.
2. solver가 저장/진화 전에 boundary node를 2차 one-sided Robin 식으로 다시 projection한다.

따라서 “실험에 실제 사용된 초기조건”은 solver projection 이후의 값이고, 이 값은 Robin BC를 만족한다.

## Robin 조건

양 끝 조건은 다음 형태다.

$$
s u_x + \lambda u = g
$$

Heat case의 값:

| 항목 | 값 |
|---|---:|
| `s_left`, `s_right` | `1.0` |
| `lambda_left`, `lambda_right` | `1.0` |
| `g_left`, `g_right` | `1.1879` |
| grid | `nx=101`, `dx=1e-2` |

검산에 사용한 discrete derivative:

$$
u_x(0) \approx \frac{-3u_0 + 4u_1 - u_2}{2\Delta x}
$$

$$
u_x(1) \approx \frac{3u_N - 4u_{N-1} + u_{N-2}}{2\Delta x}
$$

## 실제 `t=0` CSV 재검산

파일: `data/benchmarks/strict_v3_diverse_300x2/heat/2D/HSTRICTV3D_GSTEPSMIX_0071.csv`

| 항목 | 값 |
|---|---:|
| left Robin value | `1.1879` |
| right Robin value | `1.1879` |
| left error | `1.3e-15` |
| right error | `1.8e-15` |

즉 저장된 초기 상태는 수치 오차 수준에서 Robin BC를 만족한다.

## 랜덤 초기조건 생성 방식

초기 raw field는 cosine mode 합으로 생성된다.

$$
u_{raw}(x) = \mu + \sum_{k=1}^{M} a_k \cos(k\pi x + \phi_k)
$$

$$
a_k \sim \mathcal{N}\left(0, \left(\frac{A}{k}\right)^2\right),
\qquad
\phi_k \sim U(0, 2\pi)
$$

그 뒤 Robin-compatible하도록 보정항을 더한다.

$$
u(x) = u_{raw}(x) + c_1\xi + c_2\xi^2,
\qquad
\xi = \frac{x-x_0}{L}
$$

## 랜덤 세팅

`HSTRICTV3D_GSTEPSMIX_0071.json` 기준:

| 항목 | 값 |
|---|---:|
| `attempt_seed` | `841456502` |
| `ic_seed` | `1671262673` |
| `ic_amp` | `2.79e-1` |
| `ic_modes` | `14` |

## 근거

- `gen_data/generate_wave_benchmark.py:68-116` — `random_ic_robin(...)`
- `gen_data/generate_wave_benchmark.py:119-128` — 2차 one-sided Robin projection
- `gen_data/strict_heat_adapter.py:305-315` — Heat solver가 `t=0` 저장 전 Robin projection 적용
- `data/benchmarks/strict_v3_diverse_300x2/heat/json/HSTRICTV3D_GSTEPSMIX_0071.json:21-22` — `g_left`, `g_right`
- `data/benchmarks/strict_v3_diverse_300x2/heat/json/HSTRICTV3D_GSTEPSMIX_0071.json:170-173` — random seed/settings
