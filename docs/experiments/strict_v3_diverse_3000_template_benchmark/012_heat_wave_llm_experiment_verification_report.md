# Heat/Wave 방정식 LLM 실험 관련 확인 결과

작성일: 2026-06-17

## 1. 검토 목적

본 문서는 Heat Equation 및 Wave Equation 기반 LLM 실험에서 다음 사항을 정리하기 위해 작성하였다.

1. Heat Equation 실험에 사용된 초기조건이 Robin 경계조건을 만족하는지 확인한다.
2. 초기조건이 어떤 랜덤 세팅으로 생성되었는지 정리한다.
3. LLM 실험에서 사용되는 미분값이 어떤 수치 근사 방식으로 계산되는지 정리한다.
4. 정보 누설이 있는 프롬프트를 사용하더라도 LLM 실험 코드가 오류 없이 실행되는지를 확인하기 위한 기준을 정리한다.
5. Wave Equation에 대해서도 같은 실험 구조를 적용할 수 있는지 검토한다.

핵심은 LLM이 미분값을 직접 계산하는 것이 아니라는 점이다. LLM은 forcing term 후보식을 제안하고, 미분값과 residual 평가는 실험 시스템의 수치 solver 및 evaluator에서 계산된다.

---

## 2. Heat Equation 실험의 수학적 형태

실험에서 다루는 1차원 Heat Equation은 다음 형태로 쓸 수 있다.

$$
u_t(t,x) = \alpha u_{xx}(t,x) + \beta u(t,x) + \gamma f(x)
$$

여기서 각 기호의 의미는 다음과 같다.

- $u(t,x)$: 시간 $t$, 공간 $x$에서의 상태값
- $u_t(t,x)$: 시간에 대한 1차 미분
- $u_{xx}(t,x)$: 공간에 대한 2차 미분
- $f(x)$: LLM이 찾아야 하는 미지의 forcing function
- $\alpha, \beta, \gamma$: 주어진 PDE 계수

공간 구간은 1차원 구간 $x \in [0,1]$로 두며, 양 끝점에는 Robin 경계조건이 적용된다.

---

## 3. Robin 경계조건과 초기조건 만족 여부

### 3.1 Robin 경계조건의 형태

Robin 경계조건은 함수값 $u$와 미분값 $u_x$가 함께 들어가는 경계조건이다. 본 실험에서는 양 끝점에서 다음 형태를 사용한다.

$$
su_x + \lambda u = g
$$

왼쪽 경계 $x=0$에서는

$$
s_L u_x(t,0) + \lambda_L u(t,0) = g_L
$$

오른쪽 경계 $x=1$에서는

$$
s_R u_x(t,1) + \lambda_R u(t,1) = g_R
$$

으로 쓸 수 있다. 여기서

- $s_L, s_R$: 좌우 경계에서 derivative 항에 곱해지는 계수
- $\lambda_L, \lambda_R$: 좌우 경계에서 함수값 항에 곱해지는 계수
- $g_L, g_R$: 좌우 경계의 Robin 상수

실험에서는 보통 좌우 경계의 Robin 상수를 같은 값으로 둔다.

$$
g_L = g_R = g
$$

따라서 경계조건은 다음과 같이 이해할 수 있다.

$$
s_L u_x(t,0) + \lambda_L u(t,0) = g
$$

$$
s_R u_x(t,1) + \lambda_R u(t,1) = g
$$

### 3.2 초기조건 생성 방식

Heat Equation의 초기조건 $u(0,x)$는 무작위성을 갖도록 생성되지만, 최종적으로는 Robin 경계조건을 만족하도록 보정된다.

먼저 여러 개의 cosine mode를 합쳐 랜덤 field를 만든다.

$$
u_{raw}(x) = \mu + \sum_{k=1}^{M} a_k \cos(k\pi x + \phi_k)
$$

여기서

- $\mu$: 평균값
- $M$: 사용한 cosine mode 개수
- $a_k$: $k$번째 mode의 랜덤 계수
- $\phi_k$: $k$번째 mode의 랜덤 phase

계수 $a_k$는 mode 번호가 커질수록 작아지도록 설정된다. 즉 높은 주파수 성분이 지나치게 커지지 않도록 대략 다음과 같은 scale을 사용한다.

$$
a_k \sim \mathcal{N}\left(0, \left(\frac{\text{amp}}{k}\right)^2\right)
$$

이렇게 만든 $u_{raw}(x)$는 랜덤 함수이므로, 그대로는 양 끝 Robin 조건을 만족한다는 보장이 없다. 따라서 최종 초기조건은 다음과 같이 선형항과 이차항을 추가하여 만든다.

$$
u_0(x) = u_{raw}(x) + c_1 x + c_2 x^2
$$

보정계수 $c_1, c_2$는 다음 두 경계조건을 동시에 만족하도록 정해진다.

$$
s_L u_0'(0) + \lambda_L u_0(0) = g_L
$$

$$
s_R u_0'(1) + \lambda_R u_0(1) = g_R
$$

즉 두 개의 미지수 $c_1, c_2$를 두 개의 Robin 조건으로 결정한다. 이 때문에 최종 초기조건은 단순한 랜덤 field가 아니라, Robin 경계조건을 만족하도록 보정된 랜덤 초기조건이다.

### 3.3 Heat 초기조건의 Robin 조건 만족 여부

Heat Equation 실험의 초기조건은 생성 과정에서 Robin 경계조건을 만족하도록 만들어진다. 과정을 정리하면 다음과 같다.

1. 랜덤 cosine mode들의 합으로 $u_{raw}(x)$를 만든다.
2. 이 상태에서는 Robin 조건을 만족하지 않을 수 있다.
3. $c_1x + c_2x^2$ 보정항을 추가한다.
4. $c_1, c_2$는 좌우 Robin 조건을 만족하도록 계산된다.
5. 따라서 최종 초기조건 $u_0(x)$는 양 끝점에서 Robin 경계조건을 만족한다.

수치적으로는 다음 residual이 0에 가까워야 한다.

왼쪽 residual:

$$
r_L = s_L u_x(0) + \lambda_L u(0) - g_L
$$

오른쪽 residual:

$$
r_R = s_R u_x(1) + \lambda_R u(1) - g_R
$$

초기조건이 Robin 조건을 만족한다면 다음이 성립한다.

$$
|r_L| \approx 0, \qquad |r_R| \approx 0
$$

---

## 4. 초기조건의 랜덤 세팅

초기조건 생성에 사용되는 주요 랜덤 세팅은 다음과 같다.

| 항목 | 의미 |
| --- | --- |
| $g$ | Robin 경계조건의 상수값 |
| `ic_seed` | 초기조건 생성에 사용되는 random seed |
| `ic_amp` | 초기조건 cosine mode의 amplitude scale |
| `ic_modes` | 초기조건에 포함되는 cosine mode 개수 |
| `attempt_seed` | case 생성 시도 전체에 사용되는 seed |

### 4.1 Robin 상수 $g$

Robin 상수 $g$는 다음 범위에서 균등분포로 샘플링된다.

$$
g \sim \mathrm{Uniform}(-2.5, 2.5)
$$

일반적으로 좌우 경계에 같은 값을 사용한다.

$$
g_L = g_R = g
$$

### 4.2 초기조건 seed

초기조건의 랜덤성을 결정하는 seed는 case마다 별도로 정해진다.

$$
\text{ic\_seed} \in \{1,2,\dots,2^{31}-2\}
$$

같은 `ic_seed`를 사용하면 같은 랜덤 계수와 phase가 재현되므로, 동일한 초기조건을 다시 생성할 수 있다.

### 4.3 amplitude scale

초기조건의 전체 진폭은 `ic_amp`로 조절된다.

$$
\text{ic\_amp} \sim \mathrm{Uniform}(0.08,0.45)
$$

각 mode의 계수는 mode 번호 $k$에 대해 다음과 같은 scale을 갖는다.

$$
a_k \sim \mathcal{N}\left(0, \left(\frac{\text{ic\_amp}}{k}\right)^2\right)
$$

따라서 낮은 mode는 상대적으로 큰 변동을 만들고, 높은 mode는 더 작은 변동을 만든다.

### 4.4 mode 개수

초기조건에 포함되는 cosine mode 개수는 다음 범위에서 정해진다.

$$
\text{ic\_modes} \in \{6,7,8,\dots,17\}
$$

즉 최소 6개, 최대 17개의 cosine mode가 초기조건 생성에 사용된다.

### 4.5 forced solve와 zero-forcing counterfactual에서의 동일 초기조건 사용

실험에서는 forcing이 있는 경우와 forcing을 제거한 경우를 비교한다. 이때 두 경우는 같은 초기조건을 사용한다.

Forcing이 있는 경우:

$$
u_t = \alpha u_{xx} + \beta u + \gamma f(x)
$$

Forcing을 제거한 경우:

$$
u_t = \alpha u_{xx} + \beta u
$$

두 경우의 초기조건은 동일하다.

$$
u_{forced}(0,x) = u_{zero}(0,x) = u_0(x)
$$

따라서 forced trajectory와 zero-forcing trajectory의 차이는 초기조건 차이가 아니라 forcing term $f(x)$의 효과로 해석할 수 있다.

---

## 5. Robin 경계에서의 수치 미분 근사

Robin 조건에는 $u_x$가 포함되므로 경계에서 공간 1차미분을 근사해야 한다. 본 실험에서는 경계에서 2차 정확도의 one-sided finite difference를 사용한다.

공간 grid를 다음과 같이 둔다.

$$
x_i = i\Delta x, \qquad i=0,1,\dots,N-1
$$

왼쪽 경계 $x_0=0$에서의 1차미분 근사는 다음과 같다.

$$
u_x(0) \approx \frac{-3u_0 + 4u_1 - u_2}{2\Delta x}
$$

오른쪽 경계 $x_{N-1}=1$에서의 1차미분 근사는 다음과 같다.

$$
u_x(1) \approx \frac{3u_{N-1} - 4u_{N-2} + u_{N-3}}{2\Delta x}
$$

따라서 discrete Robin 조건은 다음처럼 계산된다.

왼쪽:

$$
s_L \frac{-3u_0 + 4u_1 - u_2}{2\Delta x} + \lambda_L u_0 = g_L
$$

오른쪽:

$$
s_R \frac{3u_{N-1} - 4u_{N-2} + u_{N-3}}{2\Delta x} + \lambda_R u_{N-1} = g_R
$$

이 식을 정리하면 boundary node 값을 내부 node 값과 Robin 상수로부터 갱신할 수 있다.

왼쪽 경계 node:

$$
u_0 = \frac{g_L - s_L \frac{4u_1-u_2}{2\Delta x}}
{\lambda_L - \frac{3s_L}{2\Delta x}}
$$

오른쪽 경계 node:

$$
u_{N-1} = \frac{g_R - s_R \frac{-4u_{N-2}+u_{N-3}}{2\Delta x}}
{\lambda_R + \frac{3s_R}{2\Delta x}}
$$

이 갱신은 초기조건 생성 후뿐 아니라 time stepping 과정에서도 반복적으로 적용된다. 즉 시간 evolution 중에도 boundary node가 Robin 조건을 만족하도록 유지된다.

---

## 6. Heat Equation에서 미분값이 계산되는 방식

### 6.1 공간 2차미분 $u_{xx}$

Heat Equation solver에서 내부 grid point의 공간 2차미분은 central finite difference로 근사된다.

$$
u_{xx}(x_i) \approx \frac{u_{i+1} - 2u_i + u_{i-1}}{\Delta x^2}
$$

이는 내부 grid point $i=1,2,\dots,N-2$에 대해 사용된다.

경계점에서는 central stencil을 직접 사용할 수 없으므로, 경계의 $u_{xx}$ 값은 인접한 내부값으로 대체된다.

$$
u_{xx}(x_0) = u_{xx}(x_1)
$$

$$
u_{xx}(x_{N-1}) = u_{xx}(x_{N-2})
$$

### 6.2 시간 미분 $u_t$

Heat Equation에서 $u_t$는 저장된 trajectory를 나중에 시간 방향으로 차분해서 계산하지 않는다. 대신 PDE right-hand side로부터 계산한다.

$$
u_t = \alpha u_{xx} + \beta u + \gamma f(x)
$$

실험 내부에서는 $\gamma f(x)$를 source term으로 두고 다음 형태로 계산한다.

$$
u_t = \alpha u_{xx} + \beta u + \text{source}
$$

따라서 Heat 실험에서 사용되는 $u_t$는 central time difference가 아니라 PDE 식 자체로부터 얻는 값이다.

### 6.3 시간 적분 방식

Heat Equation의 시간 evolution은 explicit Euler 방식이다. 시간 step을 $\Delta t$라고 하면 내부 grid point에 대해 다음과 같이 업데이트된다.

$$
u_i^{n+1}
= u_i^n + \Delta t\left(\alpha \frac{u_{i+1}^n - 2u_i^n + u_{i-1}^n}{\Delta x^2} + \beta u_i^n + \text{source}_i\right)
$$

업데이트 후에는 Robin boundary node가 다시 갱신된다. 따라서 내부 point는 explicit Euler 방식으로 진화하고, boundary point는 Robin 조건을 만족하도록 조정된다.

---

## 7. Wave Equation에서 미분값이 계산되는 방식

Wave Equation은 다음 형태로 쓸 수 있다.

$$
u_{tt}(t,x) = \alpha u_{xx}(t,x) + \beta u(t,x) + \gamma f(x)
$$

Heat Equation과 달리 시간미분 항이 $u_t$가 아니라 $u_{tt}$이다.

### 7.1 공간 2차미분 $u_{xx}$

Wave Equation에서도 공간 2차미분은 같은 central finite difference를 사용한다.

$$
u_{xx}(x_i) \approx \frac{u_{i+1} - 2u_i + u_{i-1}}{\Delta x^2}
$$

경계점의 $u_{xx}$는 Heat의 경우와 마찬가지로 인접 내부값을 사용한다.

$$
u_{xx}(x_0) = u_{xx}(x_1)
$$

$$
u_{xx}(x_{N-1}) = u_{xx}(x_{N-2})
$$

### 7.2 시간 2차미분 $u_{tt}$

Wave Equation의 $u_{tt}$ 역시 저장된 trajectory를 사후적으로 차분해서 계산하는 것이 아니라 PDE right-hand side로부터 계산한다.

$$
u_{tt} = \alpha u_{xx} + \beta u + \gamma f(x)
$$

즉 residual 평가에 필요한 $u_{tt}$는 solver가 사용하는 update 식과 같은 stencil에서 계산된다.

### 7.3 시간 적분 방식

Wave Equation의 시간 evolution은 leapfrog 계열의 explicit update로 이해할 수 있다.

$$
u_i^{n+1}
= 2u_i^n - u_i^{n-1}
+ \Delta t^2\left(\alpha \frac{u_{i+1}^n - 2u_i^n + u_{i-1}^n}{\Delta x^2} + \beta u_i^n + \text{source}_i\right)
$$

Wave에서도 각 step 이후 Robin boundary condition이 적용된다.

---

## 8. LLM 실험에서 미분값의 의미

LLM 실험에서 LLM은 다음과 같은 후보 forcing function을 제안한다.

$$
f_\theta(x) = \theta_0\phi_0(x) + \theta_1\phi_1(x) + \cdots + \theta_m\phi_m(x)
$$

예를 들어 다음과 같은 후보 구조를 제안할 수 있다.

$$
f_\theta(x) = \theta_0 x(1-x)\sin(2\pi x)
$$

또는

$$
f_\theta(x) = \theta_0 \tanh(20(x-0.5)) + \theta_1 x^2
$$

여기서 $\theta_0,\theta_1,\dots$는 나중에 optimizer가 맞추는 계수이다. LLM의 역할은 후보 함수의 구조를 제안하는 것이며, 미분값을 직접 계산하는 것이 아니다.

따라서 LLM 실험에서 미분값 계산은 다음과 같이 이해해야 한다.

1. LLM은 forcing 후보식 $f_\theta(x)$를 제안한다.
2. 후보식의 계수 $\theta$는 optimizer가 추정한다.
3. Heat의 $u_t$와 $u_{xx}$는 solver/evaluator에서 계산된다.
4. Wave의 $u_{tt}$와 $u_{xx}$도 solver/evaluator에서 계산된다.
5. strict benchmark 경로에서는 저장된 grid를 사후 시간차분하지 않고 solver가 계산 중 기록한 derivative trace를 사용한다.
6. weak-form 분석 경로에서는 별도로 시간차분과 basis 미분을 계산한다.

---

## 9. Strict benchmark 경로와 weak-form 보조 경로의 차이

### 9.1 Strict benchmark / residual evaluator 경로

Strict benchmark에서 residual 평가에 사용되는 미분값은 solver trace 기반이다.

Heat에서는 다음 값이 사용된다.

$$
u_t, \quad u_{xx}, \quad g_L, \quad g_R
$$

Wave에서는 다음 값이 사용된다.

$$
u_{tt}, \quad u_{xx}, \quad g_L, \quad g_R
$$

이 경로에서는 저장된 $(t,x,u)$ grid를 불러온 뒤

$$
\frac{u^{n+1}-u^{n-1}}{2\Delta t}
$$

와 같은 방식으로 $u_t$를 다시 계산하지 않는다. 대신 solver가 PDE RHS로 계산해 둔 derivative 값을 사용한다.

### 9.2 Weak-form pilot 경로

weak-form pilot은 별도의 분석 경로이다. 이 경우에는 저장된 trajectory에서 시간미분을 finite difference로 계산한다.

Heat의 시간미분은 다음 central difference를 사용한다.

$$
u_t(t_n,x_i) \approx \frac{u_i^{n+1} - u_i^{n-1}}{2\Delta t}
$$

Wave의 시간 2차미분은 다음 second central difference를 사용한다.

$$
u_{tt}(t_n,x_i) \approx \frac{u_i^{n+1} - 2u_i^n + u_i^{n-1}}{\Delta t^2}
$$

경계에서의 1차미분은 앞에서 설명한 2차 one-sided finite difference를 사용한다.

왼쪽:

$$
u_x(0) \approx \frac{-3u_0 + 4u_1 - u_2}{2\Delta x}
$$

오른쪽:

$$
u_x(1) \approx \frac{3u_{N-1} - 4u_{N-2} + u_{N-3}}{2\Delta x}
$$

basis function의 1차 및 2차 공간미분은 numerical gradient로 계산한다. 개념적으로는 다음과 같다.

$$
\phi_x(x_i) \approx \frac{\phi(x_{i+1}) - \phi(x_{i-1})}{2\Delta x}
$$

$$
\phi_{xx}(x_i) \approx \frac{\phi(x_{i+1}) - 2\phi(x_i) + \phi(x_{i-1})}{\Delta x^2}
$$

적분은 사다리꼴 적분으로 계산된다.

$$
\int_a^b h(x)\,dx \approx \sum_i \frac{h(x_i)+h(x_{i+1})}{2}\Delta x
$$

따라서 strict benchmark evaluator와 weak-form pilot은 미분값을 계산하는 방식이 다르다. strict benchmark 경로는 solver trace를 사용하고, weak-form pilot은 저장된 trajectory에 finite difference와 numerical integration을 적용한다.

---

## 10. LLM 실행 확인과 정보 누설 프롬프트 사용

LLM 실험의 기본 설정은 정보 누설을 피하는 방향이다. 일반적인 실험에서는 LLM에게 다음 정보를 직접 노출하지 않는다.

- 문제 ID
- hidden generator label
- 정답 forcing formula
- 생성 metadata
- raw data table 전체

LLM에게 제공되는 정보는 PDE 형태, 관측 가능한 scalar metric, 이전 후보식의 성능, boundary 조건 등으로 제한된다.

그러나 실험 코드가 실제로 오류 없이 실행되는지를 먼저 확인해야 할 때는 정보 누설이 있는 diagnostic prompt를 사용할 수 있다. 이 경우 목적은 LLM의 공정한 발견 능력을 평가하는 것이 아니라 다음 end-to-end 실행 경로가 정상적으로 작동하는지 확인하는 것이다.

1. LLM API 호출이 정상적으로 수행되는가?
2. LLM 응답이 저장되는가?
3. 응답에서 후보식을 parsing할 수 있는가?
4. 후보식이 validation을 통과하는가?
5. 계수 최적화가 정상적으로 수행되는가?
6. evaluator가 residual 또는 score를 계산하는가?
7. 최종 summary가 생성되는가?

정보 누설이 있는 실행 확인은 다음과 같이 해석해야 한다.

```yaml
diagnostic_only: true
prompt_leakage_allowed: true
not_for_fair_symbolic_recovery_claim: true
```

즉 정보 누설 프롬프트를 사용한 결과는 “실험 코드가 end-to-end로 실행되는지 확인한 결과”로만 해석해야 한다. 이 결과를 “LLM이 공정하게 forcing function을 발견했다”는 성능 주장에 사용해서는 안 된다.

---

## 11. Heat Equation에 대한 결론

Heat Equation에 대해서는 다음과 같이 정리할 수 있다.

1. 초기조건은 랜덤 cosine mode field로 생성된다.
2. 이후 선형/이차 보정항을 추가하여 Robin 경계조건을 만족하도록 만든다.
3. Robin 조건은 양 끝점에서 다음 형태로 적용된다.

   $$
   su_x + \lambda u = g
   $$

4. 경계에서 $u_x$는 2차 one-sided finite difference로 근사된다.
5. 내부에서 $u_{xx}$는 central second difference로 계산된다.
6. $u_t$는 시간차분이 아니라 PDE RHS로 계산된다.

   $$
   u_t = \alpha u_{xx} + \beta u + \gamma f(x)
   $$

7. 시간 evolution은 explicit Euler 방식이다.
8. LLM은 forcing 후보식 $f(x)$를 제안하고, 미분값 계산과 residual 평가는 evaluator가 수행한다.
9. 정보 누설 prompt는 실행 확인용 diagnostic smoke로는 사용할 수 있지만, 공정한 성능 평가 근거로 사용하면 안 된다.

---

## 12. Wave Equation에 대한 확장 가능성

Wave Equation도 Heat Equation과 유사한 구조로 처리할 수 있다. Wave Equation의 기본 형태는 다음과 같다.

$$
u_{tt} = \alpha u_{xx} + \beta u + \gamma f(x)
$$

Wave의 차이는 시간미분이 $u_t$가 아니라 $u_{tt}$라는 점이다.

Wave 실험에서도 다음 항목은 Heat와 동일하게 적용된다.

1. 공간 domain은 1차원이다.
2. forcing target은 $f(x)$이다.
3. Robin boundary condition을 사용한다.
4. 경계의 $u_x$는 2차 one-sided finite difference로 근사한다.
5. 내부의 $u_{xx}$는 central second difference로 근사한다.
6. LLM은 forcing 후보식만 제안한다.
7. evaluator가 미분값과 residual을 계산한다.

Wave에서 달라지는 핵심은 시간 update와 residual의 시간미분 항이다.

Heat:

$$
u_t = \alpha u_{xx} + \beta u + \gamma f(x)
$$

Wave:

$$
u_{tt} = \alpha u_{xx} + \beta u + \gamma f(x)
$$

Wave solver는 leapfrog 방식의 update를 사용하므로 다음 구조로 이해할 수 있다.

$$
u_i^{n+1}
= 2u_i^n - u_i^{n-1}
+ \Delta t^2\left(\alpha \frac{u_{i+1}^n - 2u_i^n + u_{i-1}^n}{\Delta x^2} + \beta u_i^n + \gamma f(x_i)\right)
$$

따라서 Wave Equation에 대해서도 같은 LLM 실험을 수행할 수 있는 구조가 있다. 다만 Heat와 동일한 수준의 결과 보고를 위해서는 Wave case에 대해서도 별도의 diagnostic run을 수행하고 결과를 확인해야 한다.

---

## 13. 최종 요약

| 질문 | 답변 |
| --- | --- |
| Heat 초기조건이 Robin 경계조건을 만족하는가? | 예. 랜덤 cosine field 생성 후 선형/이차 보정항을 추가하여 양 끝 Robin 조건을 만족하도록 구성된다. |
| 초기조건은 어떤 랜덤 세팅으로 생성되는가? | $g$, `ic_seed`, `ic_amp`, `ic_modes`, `attempt_seed`가 사용된다. $g \sim U(-2.5,2.5)$, $\text{ic\_amp} \sim U(0.08,0.45)$, $\text{ic\_modes} \in \{6,\dots,17\}$이다. |
| 경계에서 $u_x$는 어떻게 계산되는가? | 좌우 경계 모두 2차 one-sided finite difference를 사용한다. |
| Heat의 $u_{xx}$는 어떻게 계산되는가? | 내부 grid에서 central second difference를 사용한다. |
| Heat의 $u_t$는 어떻게 계산되는가? | 저장된 trajectory를 시간차분하지 않고 PDE RHS $\alpha u_{xx}+\beta u+\gamma f(x)$로 계산한다. |
| Wave의 $u_{tt}$는 어떻게 계산되는가? | leapfrog update와 같은 solver trace에서 PDE RHS $\alpha u_{xx}+\beta u+\gamma f(x)$로 계산한다. |
| LLM이 미분값을 직접 계산하는가? | 아니다. LLM은 forcing 후보식만 제안하고, 미분값 및 residual은 evaluator가 계산한다. |
| 정보 누설 프롬프트를 사용할 수 있는가? | 실행 확인용 diagnostic smoke 목적이라면 사용할 수 있다. 단, 공정한 LLM 성능 평가로 해석하면 안 된다. |
| Wave Equation에도 같은 실험이 가능한가? | 구조적으로 가능하다. 다만 Heat와 동일한 수준의 보고를 위해서는 Wave case에 대한 별도 실행 확인이 필요하다. |

---

## 14. 해석 범위

본 문서의 결론은 실험 구조와 수치 계산 방식에 대한 정리이다. 정보 누설 프롬프트를 사용하는 경우 그 목적은 end-to-end 실행 가능성 확인에 한정된다. 따라서 해당 결과는 LLM의 공정한 symbolic recovery 성능을 주장하는 근거가 아니라, 실험 코드 경로가 정상적으로 동작하는지 확인하는 diagnostic evidence로만 해석해야 한다.
