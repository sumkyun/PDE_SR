# 2차 실험 방법 비교

이 문서는 `experiments/2` 아래 실험들이 어떤 방법론으로 forcing `f(x)`를 복원하는지 정리한다. 특정 실행 결과, 계수 오차, 로그 경로는 포함하지 않는다.

## 공통 목표

각 실험의 공통 목표는 원본 PDE solution grid `u(t,x)`와 문제 메타데이터를 이용해 unknown forcing `f(x)`를 복원하는 것이다.

문제 메타데이터는 다음 파일에서 읽는다.

```text
data/json/<problem>.json
```

원본 grid는 다음 표준 CSV 양식을 따른다.

```text
data/2D/<problem>.csv
data/2D/<problem>_ood.csv
```

CSV 표준 형식:

```csv
t/x,0.0000,0.0100,...,1.0000
0.0000,<u(t0,x0)>,<u(t0,x1)>,...
0.0100,<u(t1,x0)>,<u(t1,x1)>,...
```

Fourier 계수 순서는 모든 실험에서 동일하게 둔다.

```text
[sin1, cos1, sin2, cos2, sin3, cos3, sin4, cos4]
```

---

## Heat 문제와 Wave 문제의 차이

Heat/diffusion 문제는 보통 다음 형태다.

```text
u_t = alpha*u_xx + beta*u + gamma*f(x)
```

이때 forcing residual은 다음이다.

```text
f(x) = (u_t - alpha*u_xx - beta*u) / gamma
```

Wave 문제는 다음 형태다.

```text
u_tt = alpha*u_xx + beta*u + gamma*f(x)
```

이때 forcing residual은 다음이다.

```text
f(x) = (u_tt - alpha*u_xx - beta*u) / gamma
```

따라서 실험 코드는 문제 JSON을 보고 `u_t`를 쓸지 `u_tt`를 쓸지 결정해야 한다.

---

## 2-1 Fourier baseline

파일:

```text
experiments/05_legacy/id_02_method_comparison/2-1_fourier_baseline/run.py
```

### 핵심 아이디어

PDE residual을 직접 계산한 뒤, 그 residual에서 얻은 `f(x)`를 Fourier basis에 least squares로 맞춘다.

### 절차

1. `data/2D/<problem>.csv`에서 `u(t,x)` grid를 읽는다.
2. 문제 종류에 따라 시간 미분항을 계산한다.
   - heat: `u_t`
   - wave: `u_tt`
3. 중심차분으로 `u_xx`를 계산한다.
4. PDE residual로 forcing target을 만든다.

```text
f(t,x) = (time_derivative - alpha*u_xx - beta*u) / gamma
```

5. 시간 방향 평균으로 `f(x)`를 만든다.
6. `f(x)`를 Fourier basis에 least squares fitting한다.

```text
sin(pi*x), cos(pi*x), ..., sin(4*pi*x), cos(4*pi*x)
```

### 장점

- 가장 단순하다.
- PDE 식과 직접 대응된다.
- LLM 없이 수치 복원 baseline을 만들 수 있다.

### 단점

- `u_t`, `u_tt`, `u_xx` 같은 finite difference에 민감하다.
- grid 저장 정밀도, 시간 간격, 공간 간격의 영향을 크게 받는다.

---

## 2-2 Weak form

파일:

```text
experiments/05_legacy/id_02_method_comparison/2-2_weakform/run.py
```

### 핵심 아이디어

`u_xx`를 내부 grid에서 직접 finite difference하지 않고, test function을 곱한 뒤 적분 형태로 변환한다.

### 절차

1. Fourier test function `phi(x)`를 고른다.
2. PDE 양변에 `phi(x)`를 곱하고 공간 적분한다.

```text
∫ f*phi dx = (1/gamma) * [ ∫ time_derivative*phi dx - alpha*∫ u_xx*phi dx - beta*∫ u*phi dx ]
```

3. `∫ u_xx*phi dx` 항은 부분적분으로 boundary term과 `u` 적분항으로 바꾼다.
4. 각 Fourier test function에 대해 RHS를 계산한다.
5. Gram matrix를 풀어 Fourier 계수를 구한다.

### 장점

- 내부에서 `u_xx`를 직접 계산하지 않는다.
- 공간 2차 미분 노이즈를 줄이려는 목적에 적합하다.

### 단점

- boundary term 처리가 중요하다.
- Robin boundary와 Fourier test function 조합이 민감할 수 있다.
- discrete quadrature와 Gram matrix 구성에 따라 결과가 달라질 수 있다.

---

## 2-3 Spectral / Galerkin

파일:

```text
experiments/05_legacy/id_02_method_comparison/2-3_spectral/run.py
```

### 핵심 아이디어

`u(t,x)` 자체를 Fourier mode에 투영해서 modal equation을 만든 뒤, mode별 forcing 계수를 복원한다.

### 절차

1. 각 시간 `t`에서 `u(t,x)`를 Fourier basis에 투영한다.

```text
U_k(t) = ∫ u(t,x) sin(k*pi*x) dx
V_k(t) = ∫ u(t,x) cos(k*pi*x) dx
```

2. 문제 종류에 따라 modal time derivative를 계산한다.
   - heat: `dU_k/dt`, `dV_k/dt`
   - wave: `d²U_k/dt²`, `d²V_k/dt²`
3. PDE를 mode별 식으로 해석한다.
4. Robin boundary에서 생기는 surface term을 보정할 수 있다.
5. mode별 forcing coefficient를 평균해 최종 계수를 얻는다.

### 장점

- forcing이 Fourier 구조라는 prior와 잘 맞는다.
- PDE를 mode 단위로 분석할 수 있다.

### 단점

- Robin boundary에서는 Fourier basis가 단순 eigenbasis처럼 동작하지 않는다.
- boundary surface term 보정이 어렵다.
- boundary와 basis mismatch에 민감하다.

---

## 2-4 Smoothing

파일:

```text
experiments/05_legacy/id_02_method_comparison/2-4_smoothing/run.py
```

### 핵심 아이디어

2-1의 직접 residual 방식에 smoothing을 추가한다. 미분 전에 `u(t,x)` grid를 부드럽게 만들어 finite difference 노이즈를 줄인다.

### 절차

1. 원본 `u(t,x)` grid를 읽는다.
2. Savitzky-Golay filter로 smoothing한다.
   - 공간 방향 smoothing
   - 시간 방향 smoothing
3. smoothing된 field에서 시간 미분항과 `u_xx`를 계산한다.
4. PDE residual로 `f(t,x)`를 만든다.
5. 시간 평균으로 `f(x)`를 만든다.
6. Fourier basis에 least squares fitting한다.
7. smoothing window, polynomial order, edge drop 등을 sweep할 수 있다.

### 장점

- 직접 residual 방식의 단순함을 유지한다.
- finite difference 전에 노이즈를 줄인다.
- 고차 시간 미분이 필요한 wave 문제에서 특히 유용할 수 있다.

### 단점

- smoothing hyperparameter가 필요하다.
- 과도한 smoothing은 고주파 mode를 약화시킬 수 있다.
- blind setting에서는 hyperparameter 선택 기준을 별도로 정해야 한다.

---

## 2-5 High precision

파일:

```text
experiments/05_legacy/id_02_method_comparison/2-5_highprecision/run.py
```

### 핵심 아이디어

원본 CSV 저장 정밀도나 sampling이 복원 오차에 미치는 영향을 확인하기 위한 self-consistency 실험이다.

### 절차

1. PDE solver로 고정밀 float64 grid를 다시 생성한다.
2. 생성된 고정밀 grid에 2-1과 같은 residual 복원 방식을 적용한다.
3. 원본 CSV 기반 결과와 비교해 저장 정밀도/수치 미분/sampling의 영향을 분리한다.

### 장점

- 데이터 저장 정밀도와 알고리즘 오차를 분리해서 볼 수 있다.
- 수치 실험의 한계를 진단하는 데 유용하다.

### 단점

- 현재 구현은 heat/diffusion 재생성용이다.
- wave 문제에는 별도 wave forward generator가 필요하다.

---

## 2-6 Fourier LLM

파일:

```text
experiments/05_legacy/id_02_method_comparison/2-6_fourier_llm/run.py
```

### 핵심 아이디어

LLM이 symbolic term structure를 제안하고, optimizer가 각 term의 coefficient를 맞춘다.

### 절차

1. 문제 설명과 이전 시도 정보를 prompt로 구성한다.
2. LLM이 candidate terms를 제안한다.
3. validator가 허용 가능한 term인지 검사한다.
4. 각 term 앞에 trainable coefficient `params[i]`를 붙인다.
5. optimizer가 residual target에 맞춰 coefficient를 최적화한다.
6. 최종 symbolic function을 Fourier basis와 비교할 수 있다.

### Fourier-only 제한

이 실험에서는 LLM 후보를 Fourier term으로 제한한다.

허용 term:

```text
np.sin(k*np.pi*x0)
np.cos(k*np.pi*x0)
```

비허용 term:

```text
x0
x0**2
1
exp(...)
임의 숫자 계수가 포함된 term
params[i]가 직접 포함된 term
```

### 장점

- 실제 LLM 기반 symbolic regression loop를 검증할 수 있다.
- LLM이 구조를 찾고 optimizer가 계수를 맞추는 역할 분리가 명확하다.
- prompt/validator를 통해 탐색 공간을 제어할 수 있다.

### 단점

- API 비용과 실행 시간이 필요하다.
- 구조를 맞춰도 coefficient 정확도는 residual target 품질과 optimizer에 좌우된다.
- forward OOD 검증은 PDE 종류별 solver가 있어야 한다.

---

## 방법별 차이 요약

| 실험 | 핵심 방식 | LLM 사용 | 주요 미분 | 특징 |
|---|---|---:|---|---|
| 2-1 | 직접 residual + Fourier LSQ | 아니오 | `u_t`/`u_tt`, `u_xx` | 가장 단순한 baseline |
| 2-2 | weak form | 아니오 | time derivative, boundary term | 내부 `u_xx` 직접 계산 회피 |
| 2-3 | spectral/Galerkin projection | 아니오 | modal time derivative | Fourier mode 단위 분석 |
| 2-4 | smoothing 후 residual | 아니오 | smoothed `u_t`/`u_tt`, `u_xx` | 미분 전 smoothing으로 안정화 |
| 2-5 | high precision self-consistency | 아니오 | 재생성 grid residual | 데이터 정밀도 영향 진단 |
| 2-6 | LLM term 제안 + optimizer | 예 | residual target 기반 | symbolic structure 탐색 검증 |

---

## 향후 필요한 것

Wave 문제까지 OOD forward 검증하려면 heat 전용 evaluator와 별도로 wave equation forward solver가 필요하다.

필요 기능:

1. `u_tt = alpha*u_xx + beta*u + gamma*f(x)` forward integration
2. Robin boundary condition 반영
3. 초기 조건 `u(x,0)`과 초기 속도 `u_t(x,0)` 처리
4. predicted `u(t,x)`와 OOD raw grid 비교
