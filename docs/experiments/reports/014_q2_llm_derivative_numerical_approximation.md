> **핵심 질문:** LLM이 생성한 코드에서 미분값이 정확히 어떤 수치 근사 방식으로 계산되는지 파악하여 정리하고 공유하기

# Q2. LLM 생성 코드에서 미분값은 어떻게 계산되는가

작성일: 2026-06-18

## 짧은 결론

**LLM이 생성한 코드 안에서는 미분값을 계산하지 않는다.**

최종 report의 LLM 생성 코드는 `x0_t`, `x1_t`라는 함수 이름을 쓰지만, 여기서 `x0_t`는 시간미분이라는 뜻이 아니라 기존 symbolic-regression runner가 쓰는 **target column 이름**이다. 실제 함수 내용은 `x0`에 대한 forcing 후보 `f_hat(x0)`와 Robin 상수 `g` 후보를 반환할 뿐이다.

예를 들어 성공 run의 최종 생성 코드는 다음 형태다.

```python
def x0_t(x0, x1, params):
    import numpy as np
    return params[0]*(sigmoid/step basis of x0) + ...

def x1_t(x0, x1, params):
    import numpy as np
    return params[0]*(1)
```

여기에는 `u_t`, `u_tt`, `u_xx`, `np.gradient`, finite difference 같은 미분 계산이 없다. LLM은 미분 근사 코드를 생성하지 않고, `f(x0)`의 후보 basis만 생성한다.

## 그렇다면 미분값은 어디서 오나

현재 strict_v3 Heat/Wave LLM 실행에서 학습 target으로 쓰는 값은 LLM 코드가 계산한 것이 아니라 **solver RHS-call trace / RHS sidecar**에서 온다.

| 이름 | 실제 의미 | LLM 생성 여부 |
|---|---|---|
| `x0_t` | forcing target `f(x0)` | 아니오. sidecar에서 만든 target column |
| `x1_t` | Robin boundary scalar `g` | 아니오. sidecar에서 만든 target column |
| LLM `def x0_t(...)` | `f_hat(x0)` 후보식 | 예. 하지만 미분 계산은 아님 |
| LLM `def x1_t(...)` | constant `g_hat` 후보식 | 예. 하지만 미분 계산은 아님 |

즉 질문의 답은 다음처럼 분리해야 한다.

1. **LLM 생성 코드 내부:** 미분 근사 없음.
2. **LLM 후보를 평가하는 target 데이터:** solver가 저장한 RHS trace에서 만들어짐.
3. **solver 내부의 미분 근사:** 아래 수치 stencil 사용.

## Heat에서 solver가 저장한 미분값

Heat PDE는 다음 형태다.

$$
u_t = \alpha u_{xx}+\beta u+\gamma f(x)
$$

solver trace에서 `u_xx`는 내부 grid point에 대해 중앙 2차 차분을 쓴다.

$$
u_{xx}(x_i) \approx \frac{u_{i+1}-2u_i+u_{i-1}}{\Delta x^2}
$$

경계의 `u_xx`는 별도 one-sided 2차미분이 아니라 인접 내부값을 복사한다.

```python
uxx[0] = uxx[1]
uxx[-1] = uxx[-2]
```

그리고 `u_t`는 저장된 trajectory를 시간차분해서 만든 값이 아니다. solver RHS에서 바로 계산한 값이다.

$$
u_t^{rhs}=\alpha u_{xx}^{rhs}+\beta u^{rhs}+\gamma f(x)
$$

Heat time stepping은 interior에 explicit Euler를 쓴다.

$$
u_i^{n+1}=u_i^n+\Delta t\left(\alpha u_{xx,i}^n+\beta u_i^n+\gamma f_i\right)
$$

Robin boundary는 `u_x`를 2차 one-sided 차분으로 계산/투영한다.

$$
u_x(0)\approx\frac{-3u_0+4u_1-u_2}{2\Delta x},\qquad
u_x(1)\approx\frac{3u_N-4u_{N-1}+u_{N-2}}{2\Delta x}
$$

근거 코드:

- `gen_data/strict_heat_adapter.py:173-188` — `u_xx`, `u_t` RHS 계산
- `gen_data/strict_heat_adapter.py:342-350` — explicit Euler update
- `gen_data/strict_heat_adapter.py:153-161`, `202-205` — Robin one-sided derivative

## Wave에서 solver가 저장한 미분값

Wave PDE는 다음 형태다.

$$
u_{tt}=\alpha u_{xx}+\beta u+\gamma f(x)
$$

`u_xx`는 Heat와 같은 중앙 2차 차분을 쓴다.

$$
u_{xx}(x_i) \approx \frac{u_{i+1}-2u_i+u_{i-1}}{\Delta x^2}
$$

경계 `u_xx`도 인접 내부값을 복사한다.

```python
uxx[0] = uxx[1]
uxx[-1] = uxx[-2]
```

`u_tt`도 저장 trajectory에서 사후 시간 2차차분한 값이 아니라 solver RHS에서 계산한 값이다.

$$
u_{tt}^{rhs}=\alpha u_{xx}^{rhs}+\beta u^{rhs}+\gamma f(x)
$$

Wave time stepping은 explicit leapfrog 형태다.

$$
u_i^{n+1}=2u_i^n-u_i^{n-1}+\Delta t^2u_{tt,i}^n
$$

근거 코드:

- `gen_data/generate_strict_benchmarks.py:1375-1391` — `u_xx`, `u_tt` RHS 계산
- `gen_data/generate_strict_benchmarks.py:1413-1424` 이후 — leapfrog solve 준비/진행
- `gen_data/generate_strict_benchmarks.py:1356-1372` — Robin one-sided derivative

## RHS sidecar가 LLM 평가 target을 만드는 방식

RHS sidecar adapter는 solver trace에서 다음처럼 `f(x)` target을 복원한다.

Heat:

$$
f(x)=\frac{u_t^{rhs}-\alpha u_{xx}^{rhs}-\beta u^{rhs}}{\gamma}
$$

Wave:

$$
f(x)=\frac{u_{tt}^{rhs}-\alpha u_{xx}^{rhs}-\beta u^{rhs}}{\gamma}
$$

그 다음 시간 방향 RHS-call 값을 평균해서 공간 grid별 `x0_t` target column을 만든다.

```python
f_points = f_field[mask, 1:-1].mean(axis=0)
```

근거 코드:

- `experiments/03_strict_v3_diverse_3000_template_benchmark/rhs_sidecar_adapter.py:107-121` — `f` 복원
- `experiments/03_strict_v3_diverse_3000_template_benchmark/rhs_sidecar_adapter.py:124-151` — `x0_t`, `x1_t` dataframe 생성

## 혼동하면 안 되는 별도 경로

`weak_form_pilot.py` 같은 별도 pilot에는 finite difference와 `np.gradient`가 있다. 하지만 이것은 현재 strict_v3 RHS-sidecar LLM run의 LLM 생성 코드가 아니다.

weak-form pilot의 방식은 별도다.

| 대상 | 방식 |
|---|---|
| Heat `u_t` | `(u[t+1]-u[t-1])/(2*dt)` |
| Wave `u_tt` | `(u[t+1]-2*u[t]+u[t-1])/dt^2` |
| basis derivative | `np.gradient(..., edge_order=2)` |
| integration | `np.trapezoid(...)` |

근거 코드:

- `experiments/02_strict_v2_llm_method_validation/weak_form_pilot.py:111-154`

## 최종 정리

질문이 “LLM이 생성한 코드에서 미분값이 어떤 수치 근사로 계산되나?”라면 답은 다음이다.

**계산되지 않는다.** LLM 생성 코드는 `f_hat(x0)`와 `g_hat` 후보식을 반환한다. 미분값 `u_t`, `u_tt`, `u_xx`는 LLM 코드 밖에서 solver가 만든 RHS trace에 들어 있고, `u_xx`는 중앙 2차 차분, `u_t`/`u_tt`는 PDE RHS 값이다. 저장 trajectory를 사후 finite difference 하는 방식이 아니다.
