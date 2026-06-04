# LLM이 제안한 f(x)·g를 어떻게 평가하나

Sampler LLM은 **forcing $f(x)$ 를 이룰 수식 항(계수 없이)** 과 **경계상수 $g$** 를 제안한다
(예: $f(x)$ 항으로 `["np.sin(np.pi*x)", "np.cos(np.pi*x)"]`). 시스템이 이 항들을 함수로
만들어 계수를 데이터에 맞춰 최적화한 뒤, MSE로 점수를 매긴다.

```
항 리스트 ──(1)──▶ 함수 코드 ──(2)──▶ 계수 최적화 ──(3)──▶ MSE 채점 ──(4)──▶ 베스트 선택
```

코드 위치: `evolution.py`(parse_candidates / evaluate_candidates / select_best),
`optimization.py`(최적화·MSE), `compare.py`(베스트 비교).

> **평가 방식은 두 가지다.** 아래 (1)~(4)는 기본값 **residual**(전처리 타깃에 맞춤).
> 두 번째 **forward**(후보 $f$·$g$ 로 PDE를 직접 풀어 관측 $u$ 와 비교)는 맨 끝 절에 정리한다.
>
> *※ 이 문서는 PDE 표기($f(x)$, $g$, 공간변수 $x$)를 쓴다. 현 코드의 내부 변수명 정합은
> 다음 단계.*

---

## 전제: MSE의 "정답(target)"은 어디서 오나

raw 데이터는 $u(t,x)$ 값**뿐**이다. $u_t$, $u_{xx}$, $u_x$ 같은 미분값은 알지 못한다 —
**전처리(`preprocess_pde.py`)에서 유한차분으로 근사 계산**해, 맞출 타깃을 미리 만들어
`data/sr/ID_01/*.csv` 에 저장한다:

- **forcing 타깃** ($f(x)$ 추정값): $\displaystyle \frac{u_t - \alpha\,u_{xx} - \beta\,u}{\gamma}$ — 중심차분 + 시간평균
- **경계 타깃** ($g$ 추정값): $s\,u_x + \lambda\,u$ — 2차 편측차분

즉 아래 모든 MSE는 **후보 함수 출력 vs 이 미리 계산된 타깃** 사이의 오차다. $u$ 나 $u_t$ 를
직접 비교하는 게 아니고, $u_{tt}$ 같은 고차 미분은 필요 없다. 필요한 1·2차 미분만
수치근사하며, **이 근사가 3자리 유효숫자 데이터에서 노이즈의 근원**이다.

이 타깃은 전처리에서 **딱 한 번** 만들어진다. SR 루프는 매 반복 그 값을 **읽기만** 하고
유한차분을 다시 계산하지 않는다 — 반복마다 바뀌는 건 LLM이 제안하는 항 조합과 그에 맞춰
최적화되는 계수뿐이다.

---

## (1) 항 리스트 → 함수 코드  · `parse_candidates`

- `utils.validate_terms` 로 검증(허용 안 된 변수, **항 5개 초과** 등 거르기).
- `utils.terms_to_function_code` 로 각 항 앞에 학습 파라미터를 붙여 함수로 만든다
  (**상수항 자동추가 없음** — 필요하면 LLM이 `"1"` 을 직접 제안). 예: $f$ 항이
  `["np.sin(np.pi*x)", "np.cos(np.pi*x)"]` 이면

$$f(x) = \theta_1\sin(\pi x) + \theta_2\cos(\pi x)$$

- 검증 실패한 후보는 버린다.

## (2) 계수 최적화  · `optimization.py`, `_evaluate_single_candidate`

후보마다 계수를 맞춘다. **손실 = 학습데이터 MSE** ($x_j$ = 공간 격자점, $y_j$ = 전처리
forcing 타깃):

$$\mathrm{loss}(\theta) = \frac{1}{N}\sum_{j=1}^{N}\bigl(f_\theta(x_j) - y_j\bigr)^2$$

예측이 NaN/Inf 또는 예외이면 페널티 $10^{10}$ 을 부과한다. 세 가지 방법으로 풀고 **가장 낮은
MSE**를 채택:

| 방법 | 내용 |
|------|------|
| BFGS | 초기값 `ones`에서 국소 최적화 (`maxiter=400`, `gtol≈1e-9`) |
| DE | Differential Evolution 전역 탐색 (`bounds=±100`, `popsize=20`, `maxiter=1000`, `seed=42`) |
| DE+BFGS | DE 결과를 BFGS로 다듬기 (하이브리드) |

> `--use_differential_evolution false` 면 BFGS만 쓴다. DE는 전역 탐색이라 느리지만,
> Fourier 항처럼 국소최적에 빠지기 쉬운 경우 더 안정적이다.

후보의 점수는 이때 얻은 **학습(train) MSE** 이다.

## (3) 채점  · `calculate_scores`

선택된 베스트 후보에 대해 세 데이터셋 각각의 MSE를 계산한다:

- `train` / `test_id` : in-distribution (학습에 쓴 분포)
- `test_ood` : out-of-distribution (긴 시간 ood 데이터) — **일반화 확인용**

## (4) 베스트 선택  · `select_best`, `update_global_best`, `compare.is_better_than`

- **$f$·$g$ 각각 독립 선택**: forcing $f$ 와 경계상수 $g$ 에서 train MSE가 가장 낮은
  후보를 골라 합쳐 **합성(composite) 베스트**를 만든다.
- **반복 간 누적**: `update_global_best` 가 더 낮은 MSE가 나오면 갱신(단조 개선).
- **비교**: `compare.is_better_than` 가 점수를 우선순위로 비교(가장 잘 맞는 쪽이 먼저 승부를
  가름).

매 반복 결과는 `logs/<problem>/.../report/` 에 저장되고, 최종 `final_report.txt` 에
복원된 $f$·$g$ 식·MSE가 기록된다.

---

## 목적함수 (수식)

후보 $f$ 가 기저항 $\varphi_1,\dots,\varphi_m$ (계수 $\theta=(\theta_1,\dots,\theta_m)$)으로
이루어질 때(상수항 자동추가 없음), 손실은 학습데이터 MSE:

$$f_\theta(x) = \sum_{k=1}^{m}\theta_k\,\varphi_k(x),
\qquad
\mathcal{L}(\theta) = \frac{1}{N}\sum_{j=1}^{N}\bigl(f_\theta(x_j) - y_j\bigr)^2$$

최적화기는 $\theta^{*} = \arg\min_\theta \mathcal{L}(\theta)$ 를 풀고, 점수는
$\mathcal{L}(\theta^{*})$. 두 미지의 구체형:

- **forcing $f(x)$**: 타깃 $\displaystyle y_j = \frac{u_t - \alpha\,u_{xx} - \beta\,u}{\gamma}$, 기저 $\varphi_k \in \{\sin(k\pi x),\,\cos(k\pi x)\}$

$$\mathcal{L}_f(\theta) = \frac{1}{N}\sum_{j}\Bigl(\sum_k \theta_k\,\varphi_k(x_j) - y_j\Bigr)^2$$

- **경계상수 $g$**: 기저 없음 $\Rightarrow$ 모델은 상수 $c$, 타깃 $y_j = s\,u_x + \lambda\,u$

$$\mathcal{L}_g(c) = \frac{1}{N}\sum_{j}\bigl(c - y_j\bigr)^2
\quad\Longrightarrow\quad
c^{*} = \frac{1}{N}\sum_{j} y_j = \hat{g}$$

  즉 $g$ 는 **경계 측정값들의 평균** 으로 회수된다(노이즈를 평균으로 지움).

---

## 채점 예시 (실제 학습 데이터, 99행)

타깃 $y_j$ 는 전처리에서 만든 forcing 추정값. 후보의 계수를 맞춘 뒤
$\mathrm{MSE} = \frac{1}{N}\sum_j \bigl(f_\theta(x_j) - y_j\bigr)^2$ 로 채점한다.

| 후보 $f(x)$ (구조) | 계수 피팅 결과 | MSE | 해석 |
|---|---|---|---|
| **B**: $c\cdot\sin(\pi x)$ — 1항, 부실 | c=0.745 | **3.239** | 항이 모자라 못 맞춤 |
| **A**: 8개 Fourier 항 — 구조 맞음 | 계수 ≈ 정답 (`0.46, 1.17, 1.57, −0.57, …` vs `0.6, 1.4, 1.4, −0.2, …`) | **0.086** | 노이즈 바닥 근처 |
| **경계 $g$**: 상수만 | 상수 = 평균 = 1.391 (정답 1.43526) | **0.0023** | 경계 노이즈 수준 |

후보 A가 B보다 MSE가 ~38배 낮으므로 $f$ 의 베스트로 채택된다. $g$ 는 상수 모델이 1.39 를
잡고 MSE는 측정 노이즈 바닥에 도달한다.

> 첫 3행: $(x=0.01,\ y=2.696)$, $(0.02,\ 2.371)$, $(0.03,\ 2.453)$. 후보 $f$ 에 $x$ 를
> 넣은 값과 이 타깃을 비교한다.

---

## 평가 방식 옵션: residual vs forward

위 (1)~(4)는 **residual** 방식이다. 두 번째 옵션은 **forward** 방식이다.

### residual (현재 기본)
전처리에서 만든 forcing·경계 타깃에 후보를 맞춘다. $f$·$g$ 를 **분리**해 회귀하고 빠르다.
대신 유한차분 타깃의 노이즈를 탄다.

### forward (정방향 PDE 풀이)
후보 forcing $f(x)=\sum_k \theta_k\varphi_k(x)$ 와 경계상수 $g$ 로 **PDE를 직접 푼다**:

$$u_t = \alpha\,u_{xx} + \beta\,u + \gamma\,f(x),\quad s\,u_x+\lambda u = g,\quad u(0,\cdot)=u_{\text{obs}}(0,\cdot)$$

PDE가 $(\theta, g)$ 에 **선형**이라 중첩으로 예측 해가 아핀이 된다:

$$u_{\text{pred}} = u_0 + \sum_k \theta_k v_k + g\,w$$

($u_0$=자유진화, $v_k$=모드 $k$ 응답, $w$=단위 경계 응답). 따라서 **선형 최소제곱** 한 번으로
최적 $(\theta, g)$ 를 구한다. 점수는 **관측 격자 전체**에 대한 u-MSE:

$$\mathrm{MSE}_u = \frac{1}{N_t N_x}\sum_{i,j}\bigl(u_{\text{pred}}(t_i,x_j) - u_{\text{obs}}(t_i,x_j)\bigr)^2$$

이 방식은 해 $u$ 자체를 맞추므로 **$f$·$g$ 가 결합(joint)** 되어 함께 평가된다.

### 두 방식 비교 (ID_01 실측 검증)

| 항목 | residual | forward |
|---|---|---|
| 맞추는 대상 | forcing·경계 타깃 | 관측 $u(t,x)$ 전체 |
| $f$·$g$ 관계 | 분리 | 결합 |
| $f$ 계수 복원 (in-dist) | RMS ≈ 0.31 | RMS ≈ 0.44 |
| $f$ 계수 복원 (긴 시간 ood) | — | RMS ≈ 0.15 |
| $u$ 재현 정확도 | — | u-MSE ≈ 5×10⁻⁷ (매우 정확) |
| 비용 | 싸다 | PDE를 여러 번 풀어 비쌈 |

> **trade-off**: forward는 $u$ 를 거의 완벽히 재현하지만, 확산이 $f$ 를 평활화해 짧은 in-dist
> 구간에선 $u$ 가 $f$ 의 디테일에 둔감하다 → $f$ 계수 역산이 **ill-conditioned**(in-dist
> RMS 0.44, 시간이 길수록 개선). residual은 $f$ 를 직접 미분으로 뽑아 계수는 더 정확하나
> 유한차분 노이즈를 탄다. 둘은 **상보적**이라 옵션으로 고를 수 있게 둔다.
>
> *(이 방식은 솔버·LSQ 수치 검증 완료. 코드 구현은 다음 단계 — 현재는 문서화 단계.)*

---

## 우리 문제에서의 의미

- **forcing $f(x)$**: MSE가 낮을수록 제안한 Fourier 조합이 정답 forcing에 가깝다.
- **경계상수 $g$**: 타깃이 상수라, 잡항 계수는 0으로 수렴하고 **상수항이 $g$** 를 잡는다.
  MSE는 경계 측정 노이즈 수준까지 내려간다.
- `test_ood` MSE가 train과 비슷하면, 찾은 $f$·$g$ 가 ood 구간에서도 성립한다는 뜻.

> **"노이즈"는 인위로 추가한 게 아니다.** raw 데이터가 `-2.43E-01` 처럼 **3자리
> 유효숫자**로만 저장돼 각 $u$ 값에 반올림 오차 $\delta u\approx 5\times10^{-4}$ 가 이미
> 들어있다. forcing은 $u_{xx}=(\cdots)/dx^2$ 로 이 오차를 $1/dx^2=10^4$ 배 증폭하고
> $1/\gamma$ 로 더 키운다 → 한 시점 추정은 $\pm6$ 수준, 시간평균으로 RMS≈0.31 까지 낮춘
> 것. 따라서 forcing의 MSE는 0이 아니라 이 바닥 근처에서 멈추는 게 정상이다.
> 더 깨끗하게 하려면 **데이터를 더 높은 정밀도로 다시 생성**해야 한다.
