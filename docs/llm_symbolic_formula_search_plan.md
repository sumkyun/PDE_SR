# LLM 가설-검증 기반 symbolic source formula 탐색 계획

## 핵심 아이디어

LLM을 정답 생성기가 아니라 **가설 생성기**로 사용한다. LLM은 가능한 $f(t,x)$ 수식 구조를 여러 개 제안하고, 실제 선택은 residual/forward solver가 한다.

즉 구조는 다음과 같다.

```text
관측 u(t,x)
  -> source target 또는 forward validation 구성
  -> LLM이 f(t,x) 후보 가설 생성
  -> 계수 fitting
  -> train/validation/OOD + forward solve 검증
  -> 실패 패턴을 LLM에 피드백
  -> 다음 후보 생성
```

## 문제 형태

찾을 식은 다음처럼 둔다.

$$
\hat f(t,x)=\sum_{k=1}^{K}\theta_k\phi_k(t,x)
$$

- LLM 역할: basis/function term $\phi_k(t,x)$의 구조 제안
- optimizer 역할: 계수 $\theta_k$ fitting
- evaluator 역할: source error, forward solution error, complexity로 선택

LLM이 계수 숫자를 직접 맞히게 하지 않는다. 계수는 항상 least squares/ridge/forward fitting으로 맞춘다.

## LLM에게 줄 정보

LLM에게는 정답 formula나 source family metadata를 주면 안 된다. 대신 다음만 준다.

- PDE 종류: heat 또는 wave
- 알려진 계수: $\alpha,\beta,\gamma$
- 사용 가능 변수: `t`, `x`
- 관측 데이터 split: train/test-id/OOD 범위
- 이전 후보의 fitted formula, train/test-id metric, complexity
- residual map 요약:
  - residual이 큰 시간/공간 구간
  - 시간 방향 oscillation 여부
  - 공간 방향 frequency 힌트
  - localized peak 여부
  - separable 구조처럼 보이는지 여부

중요: OOD는 최종 보고용으로 남기고, 후보 선택 피드백에는 train + validation/test-id 중심을 쓰는 것이 좋다.

## LLM 출력 형식

한 번에 후보 5--10개를 내게 한다.

각 후보는 다음 정보를 포함한다.

```json
{
  "formula": "params[0]*(x*(1-x)*np.sin(np.pi*x)*np.sin(2*np.pi*t)) + params[1]*(x*(1-x)*t)",
  "hypothesis": "localized or oscillatory time-space source with boundary-compatible envelope",
  "expected_strength": "captures time-space interaction",
  "risk": "may overfit if frequency is wrong"
}
```

규칙:

- `params[k]`는 바깥 계수로만 사용한다.
- frequency, center, width, phase는 LLM이 숫자 상수로 제안한다.
- 각 additive term은 자기 계수를 가져야 한다.
- 허용 함수는 `sin`, `cos`, `exp`, polynomial, product, envelope 등으로 제한한다.
- 너무 복잡한 식은 거부한다.

## 검증 방식

### 1. Residual/source fitting

관측 데이터에서 source target을 만든다.

Heat:

$$
q_{target}=u_t-\alpha u_{xx}-\beta u
$$

Wave:

$$
q_{target}=u_{tt}-\alpha u_{xx}-\beta u
$$

후보 $\hat f$에 대해 $\hat q=\gamma \hat f$를 만들고 train split에서 계수를 fitting한다. 이후 validation/test-id에서 q NMSE와 correlation을 본다.

### 2. Forward solve validation

상위 후보는 PDE solver에 넣어서 직접 $\hat u(t,x)$를 생성한다.

$$
\hat u = \mathcal{S}(\hat f; \alpha,\beta,\gamma,IC,BC)
$$

그 다음 관측 $u(t,x)$와 비교한다. source target만 잘 맞고 forward rollout이 나쁘면 탈락시킨다.

### 3. Complexity penalty

단순 train MSE만 보면 generic library처럼 overfit된다. 따라서 점수는 다음처럼 둔다.

$$
Score = NMSE_{val}(q) + \lambda_u NMSE_{val}(u) + \lambda_c Complexity(\hat f)
$$

Complexity는 term 개수, 연산자 수, frequency 크기, bump 개수 등을 반영한다.

## 반복 피드백 설계

각 iteration 후 LLM에게 다음을 요약해서 준다.

```text
Best formula so far:
  formula: ...
  train q_nmse: ...
  val q_nmse: ...
  forward u_nmse: ...
  complexity: ...

Failure analysis:
  - train good but val bad -> too complex / overfit
  - residual has periodic time error -> add/change time Fourier factor
  - residual localized near x=... and t=... -> try localized bump
  - boundary mismatch -> include x*(1-x) envelope
  - wave case unstable -> avoid high temporal frequency or validate forward solve

Next instruction:
  propose structurally different formulas, not just coefficient changes.
```

LLM에게 “점수만” 주면 개선 방향을 모른다. residual map/frequency/localization 같은 구조적 피드백을 줘야 한다.

## Search 전략

단순히 매번 새 후보를 뽑는 것보다 population을 유지하는 게 좋다.

1. 초기 후보 다양화
   - polynomial
   - Fourier
   - localized bump
   - separable time-space product
   - mixed term

2. 후보 fitting 및 ranking
   - train에서 계수 fitting
   - validation으로 구조 선택
   - OOD는 최종 보고용

3. LLM mutation
   - term 추가
   - term 제거
   - frequency 변경
   - envelope 추가
   - time factor 추가
   - bump center/width 변경
   - product 구조로 변경

4. Hall-of-fame 유지
   - 가장 좋은 단순식
   - 가장 좋은 validation식
   - 가장 좋은 forward식
   - family가 다른 후보 몇 개

## 현재 결과에서 배운 설계 원칙

- `raw_finite_difference`가 매우 좋으므로, source target 자체는 꽤 신뢰할 수 있다.
- 하지만 raw FD는 symbolic formula가 아니므로, 이를 LLM이 맞춰야 할 관측 target/피드백으로 쓰면 된다.
- `generic_library_ridge`는 train은 좋고 OOD가 나쁘므로, train score만으로 후보를 고르면 안 된다.
- `oracle_library_upper_bound`가 거의 완벽하므로, 핵심 병목은 coefficient fitting이 아니라 **좋은 term 구조를 찾는 것**이다.
- wave는 $u_{tt}$ 때문에 더 민감하므로 forward validation을 반드시 넣어야 한다.

## 가장 추천하는 구현 순서

1. **LLM candidate generator**
   - 입력: PDE 설명, allowed grammar, best/previous result, residual summary
   - 출력: 5--10개 formula JSON

2. **Formula validator**
   - AST whitelist
   - 변수는 `t`, `x`, `params[k]`만 허용
   - params는 outer coefficient로만 허용
   - max terms/max ops 제한

3. **Coefficient fitter**
   - linear-in-params이면 ridge/least squares
   - nonlinear constants까지 열고 싶으면 2단계: LLM constant grid search 또는 local optimization

4. **Evaluator**
   - q NMSE/corr: train, validation, OOD
   - forward u NMSE: 상위 후보만
   - complexity penalty
   - symbolic support size

5. **Feedback builder**
   - 수치 점수 + 실패 원인 + residual 구조 요약을 LLM에게 반환

6. **Iterative loop**
   - 20--50 iteration
   - hall-of-fame 유지
   - validation 기준으로 selection
   - OOD는 마지막에만 보고

## 논문에 쓸 수 있는 방법 설명 문단

We use the LLM as a symbolic hypothesis generator rather than as a numerical optimizer. At each iteration, the LLM proposes several candidate structures for the unknown source $f(t,x)$ under a restricted grammar. The continuous coefficients of each candidate are then fitted by numerical least squares or ridge regression using the training residual target. Candidate formulas are ranked by validation source error, forward PDE reconstruction error, and expression complexity. The best candidates and their structured failure modes are fed back to the LLM, which proposes revised hypotheses in the next iteration. This separates creative symbolic search from rigorous numerical verification and prevents accepting unverified LLM-generated equations.
