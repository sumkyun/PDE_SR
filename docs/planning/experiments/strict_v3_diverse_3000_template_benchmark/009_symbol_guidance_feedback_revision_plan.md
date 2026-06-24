# 009 Symbol guidance and feedback revision plan for 50-iteration heat SR run

대상 로그:

```text
experiments/03_strict_v3_diverse_3000_template_benchmark/006_heat_llm_top_effect_50/top10_50iter_key_env/iterative_sr/logs/HSTRICTV3D_GSTEPSMIX_0071/google_gemini-2.5-flash-lite/desc_de_20260610_150521
```

이 문서는 **분석 및 수정 계획만** 기록한다. 코드, 프롬프트 템플릿, 실험 runner는 수정하지 않았다.

## 1. 대상 케이스 정답

케이스:

```text
HSTRICTV3D_GSTEPSMIX_0071
```

정답 forcing은 smooth step 두 개의 선형 조합이다. 표시용으로 수식 내부 숫자는 소수 둘째 자리까지 쓴다.

```text
f(x) =
-22.26 * 1/(1 + exp(-44.77*(x - 0.52)))
+  9.91 * 1/(1 + exp(-38.42*(x - 0.61)))
```

즉 LLM이 찾아야 했던 핵심 primitive는 다음이다.

```text
step/logistic near center 0.52, sharpness about 44.77
step/logistic near center 0.61, sharpness about 38.42
```

`tanh(a*(x-c))`는 logistic step과 서로 변환 가능한 step 계열 primitive로 볼 수 있다. 예를 들어 `tanh(20*(x-0.50))`는 logistic sharpness 약 `40`의 step과 비슷하다.

## 2. 50회 진화에서 실제로 일어난 변화 요약

50회 중 global best가 실제로 갱신된 회차는 다음뿐이다.

| iteration | best f MSE | global best | 선택된 구조 요약 | 해석 |
| ---: | ---: | ---: | --- | --- |
| 1 | `1.6557e+01` | `1.6557e+01` | `sin(3πx) + rational(center=0.70)` | 시작점. step 정답과 거리가 큼. |
| 2 | `3.6117e+00` | `3.6117e+00` | `tanh(60(x-0.50)) + gaussian(0.20) + sin(πx) + x^3` | 첫 큰 개선. tanh step이 정답 step 일부를 잡음. |
| 7 | `3.5852e+00` | `3.5852e+00` | `x^2 + gaussian(0.10) + tanh(10(x-0.70)) + cos(πx)` | 매우 작은 개선. 구조적으로는 여전히 혼합 잡음이 큼. |
| 20 | `3.2533e+00` | `3.2533e+00` | `tanh-window(0.20~0.80) + gaussian*cos + x^2` | step/window 계열로 개선. 단, 실제 center는 너무 넓게 잡힘. |
| 21 | `2.7767e+00` | `2.7767e+00` | `tanh-window(0.20~0.80) + gaussian*cos + x` | 20회차 변형으로 추가 개선. |
| 49 | `1.6771e+00` | `1.6771e+00` | `tanh(20(x-0.50)) + sin(4πx) + rational(center=0.20)` | 최종 best. 첫 step은 유사하지만 두 번째 step은 rational로 대체됨. |

최종 best:

```text
f_hat(x) =
-10.61 * tanh(20.00*(x - 0.50))
- 0.01 * sin(4.00*pi*x)
-12.09 * 1/(1 + 10.00*(x - 0.20)^2)
```

최종 수치:

```text
f residual MSE = 1.6771e+00
OOD NMSE       = 1.5440e-03
final-t NMSE   = 7.1347e-04
```

판정:

```text
수치 fitting은 꽤 좋아졌지만, symbolic formula match는 실패.
첫 번째 step 계열은 부분적으로 찾았고, 두 번째 step은 못 찾음.
```

## 3. 지금 문제: 사용 가능한 기호를 너무 넓고 잘못 알려줬다

50회 run의 sampler prompt에는 다음 종류의 broad allowed shape가 들어갔다.

```text
np.sin/np.cos Fourier terms
np.tanh smooth steps
np.exp Gaussian bumps
localized products
rational smooth terms
powers / polynomials
```

그리고 실제 prompt에는 `forcing family hint: smooth_step_combo`, `grammar=GSTEP`, `shape=SMIX` 같은 힌트도 있었다. 이는 두 문제가 동시에 있다.

1. **너무 넓은 primitive menu**라서 Gaussian/rational/trig가 계속 튀어나왔다.
2. **family/bucket 힌트는 clean discovery 관점에서는 hidden metadata leakage**다.

따라서 앞으로는 실험 목적을 둘로 분리해야 한다.

### Track A: clean no-leak discovery

- 정답 family, grammar bucket, shape bucket을 알려주지 않는다.
- 단, 전체 benchmark에 공통으로 허용되는 안전한 primitive grammar만 알려준다.
- 이 경우 Gaussian/rational을 전역에서 빼면 해당 family 정답은 못 맞추므로, corpus 전체 평가에는 부적합할 수 있다.

### Track B: grammar-aware symbolic search

- 이 실험은 “정답 family를 맞추는 능력”이 아니라 “주어진 primitive grammar 안에서 parameter/structure를 찾는 능력”을 보는 실험으로 명시한다.
- 이 경우 케이스별 또는 family별로 사용 가능한 primitive set을 알려줄 수 있다.
- 이 track에서는 `smooth_step_combo` 케이스에 Gaussian/rational을 허용하지 않는 것이 맞다.

현재 사용자가 원하는 방향은 Track B에 가깝다. 즉 이 케이스에서는 “사용 가능한 기호”를 알려줘서 쓸데없는 Gaussian/rational 탐색을 막는 실험을 따로 해야 한다.

## 4. 이 케이스에 알려줄 symbol set 제안

`HSTRICTV3D_GSTEPSMIX_0071` 같은 smooth step combo 케이스의 grammar-aware 실험에서는 다음만 허용하는 것이 적절하다.

### 허용 primitive

```text
1
x0
np.tanh(a*(x0-c))
1/(1 + np.exp(-a*(x0-c)))
np.tanh(a*(x0-c1)) - np.tanh(a*(x0-c2))
1/(1 + np.exp(-a*(x0-c1))) - 1/(1 + np.exp(-a*(x0-c2)))
```

내부 상수 범위는 정답을 직접 주지 않는 넓은 탐색 범위로 둔다.

```text
center c: 0.05 ~ 0.95
sharpness a: 5 ~ 100
number of step atoms: 1 ~ 3
```

### 비권장 또는 금지 primitive

이 케이스에서는 다음을 금지하거나 강하게 비권장해야 한다.

```text
np.exp(-((x0-c)/w)**2)          # Gaussian bump
1/(1 + a*(x0-c)**2)             # rational bump
np.sin(k*np.pi*x0), np.cos(...) # Fourier, unless residual shows oscillatory sign changes
x0**n only candidates           # polynomial-only surrogate
localized Gaussian * trig       # unnecessary product surrogate
```

이유:

- 정답은 bump가 아니라 step transition이다.
- Gaussian/rational은 step의 불연속적 변화 구간을 surrogate로 대충 맞추지만, symbolic parameter match에는 방해된다.
- 실제 50회 로그에서 Gaussian/rational/trig는 반복적으로 proposal space를 오염시켰고, 최종 best에도 rational surrogate가 남았다.

## 5. 있었으면 유의미했을 피드백

50회 로그에는 별도 hypothesis feedback이 없었다. 실제로 들어간 것은 `previous attempt`와 broad shape guidance뿐이었다. 아래는 각 구간에서 들어갔으면 효과가 있었을 가능성이 높은 피드백이다.

### 5.1 Iteration 1 이후

iteration 1 best:

```text
sin(3πx) + rational(center=0.70)
f MSE = 1.6557e+01
```

유효했을 피드백:

```text
The current best uses sinusoidal/rational terms and still has high f MSE.
Do not continue with Fourier or rational bumps for this case.
Try one or two monotone step terms instead:
- np.tanh(a*(x0-c))
- 1/(1 + np.exp(-a*(x0-c)))
Use centers in the high-residual region, roughly x0=0.45~0.75, and sharpness 20~80.
```

예상 효과:

- 실제 iteration 2에서 `tanh(60*(x0-0.5))`가 들어오며 MSE가 `1.6557e+01`에서 `3.6117e+00`으로 크게 줄었다.
- 따라서 초반부터 step primitive를 명시하고 rational/sin을 약화했으면 더 빨리 수렴했을 가능성이 높다.

### 5.2 Iteration 2 이후

iteration 2 best:

```text
tanh(60(x0-0.50)) + gaussian(0.20) + sin(πx) + x^3
f MSE = 3.6117e+00
```

유효했을 피드백:

```text
The sharp step near x0=0.50 is the useful component.
Keep a step term near x0=0.50, but replace Gaussian/sine/polynomial distractors with a second nearby step.
Try two-step candidates with centers separated within x0=0.45~0.75.
Do not replace the second step with Gaussian or rational bumps.
```

예상 효과:

- 이 케이스의 정답은 실제로 center 약 `0.52`, `0.61`의 two-step structure다.
- iteration 2에서 이미 첫 step 근처를 잡았으므로, 이 시점의 핵심은 “두 번째 step을 추가하라”였지 “더 다양한 shape를 섞어라”가 아니었다.

### 5.3 Iteration 20~21 이후

iteration 20~21 best:

```text
tanh(50(x0-0.20)) - tanh(50(x0-0.80)) + gaussian*cos + x or x^2
f MSE = 2.7767e+00
```

유효했을 피드백:

```text
The window-step structure improved the score, but its edges are too broad and too far apart.
Do not add Gaussian-cosine products.
Refine the window into two adjacent step atoms inside the residual-active interval rather than edges at 0.20 and 0.80.
Try centers around 0.45~0.70 with sharpness 20~80.
```

예상 효과:

- window-step이 개선을 만들었다는 사실은 step 계열이 맞다는 증거다.
- 하지만 `0.20~0.80` window는 정답 center `0.52`, `0.61`과 다르다.
- 피드백은 “window를 더 넓게/복잡하게”가 아니라 “transition center를 residual 구간으로 좁혀라”였어야 한다.

### 5.4 Iteration 27~30 반복 구간 이후

반복된 구조:

```text
tanh(30(x0-0.70)) + x^3 + sin(2πx)
f MSE = 5.3838e+00
```

유효했을 피드백:

```text
This exact structure is worse than the global best, so do not repeat it.
The center 0.70 single-step structure is insufficient.
Remove sin and polynomial distractors; return to two nearby step atoms.
```

예상 효과:

- 27~30회차는 거의 같은 구조를 반복했다.
- duplicate ban이 단순 string matching이 아니라 “score-regressed structural duplicate ban”으로 작동했어야 한다.

### 5.5 Iteration 49 이후

iteration 49 best:

```text
tanh(20(x0-0.50)) + sin(4πx) + rational(center=0.20)
f MSE = 1.6771e+00
```

유효했을 피드백:

```text
The tanh step near x0=0.50 is useful.
The sin term has near-zero fitted coefficient and should be pruned.
The rational term is likely acting as a surrogate for a missing second step.
Replace rational(center=0.20) with a second step/logistic term, not with Gaussian/rational/trig.
Try another step center in x0=0.55~0.70 with sharpness 20~80.
```

예상 효과:

- 최종 best의 `sin(4πx)` 계수는 약 `-0.01`로 사실상 의미가 없다.
- rational은 정답 심볼이 아니며, missing second step의 surrogate로 보인다.
- 이 피드백이 있었다면 50회차가 49회차를 그대로 반복하지 않고, second step 탐색으로 이어졌을 가능성이 있다.

## 6. 실제로 나왔던 형편없거나 도움이 거의 안 된 피드백/문구

이 50회 로그에는 별도의 scientist/hypothesis feedback은 없었다. 그래서 아래는 sampler prompt 및 sampler reasoning에 실제로 등장한 “피드백성 문구/방향성” 중 문제 있는 것들이다.

### 6.1 `Allowed shapes`가 너무 넓음

문제 문구 요약:

```text
Allowed shapes: powers, sin/cos, tanh, Gaussian, localized products, rational
Useful basis families include Gaussian bumps and rational bumps
```

왜 나쁜가:

- 이 케이스 정답은 two-step logistic이다.
- Gaussian/rational/trig를 열어두자 LLM이 거의 매 회차마다 이를 섞었다.
- 최종 best도 rational surrogate를 포함했고, exact symbolic match를 방해했다.

### 6.2 “shape diversity”가 목적함수를 압도함

문제 문구 요약:

```text
Try at least one localized candidate and one mixed/global candidate.
Do NOT default to only low-frequency Fourier terms.
Switch to localized Gaussian, polynomial, tanh step, rational bump, or products.
```

왜 나쁜가:

- 이 지시는 score/residual 기반 개선이 아니라 다양성 자체를 목표로 만든다.
- LLM은 “맞는 구조를 좁히기”보다 “서로 다른 family 섞기”를 반복했다.
- iteration 20~21의 개선 후에도 Gaussian-cosine product 같은 부가 항이 계속 남았다.

### 6.3 Iteration 28의 잘못된 자기평가

실제 LLM reasoning:

```text
The previous attempt was successful, retaining its core components...
```

문제:

- iteration 27의 선택 후보는 `f MSE = 5.3838e+00`으로 global best `2.7767e+00`보다 나빴다.
- 그런데 “successful”이라고 잘못 평가하면서 iteration 28에서 같은 구조를 반복했다.
- 이건 score-aware feedback이 없어서 생긴 명백한 실패다.

### 6.4 반복 후보를 “minor variation”으로 착각

반복 구간:

```text
27~30: tanh(30*(x0-0.7)) + x^3 + sin(2πx)
34~35: gaussian(0.5) + tanh(30*(x0-0.5)) + sin(3πx)
37~39: tanh(30*(x0-0.5)) + gaussian*sin + x^3
44~45: tanh(20*(x0-0.5)) + x^2
```

문제:

- term 순서만 바꾸거나 거의 같은 구조를 재제안했다.
- 단순 exact string duplicate ban으로는 부족하다.
- canonicalized structural duplicate와 score-regressed duplicate를 막아야 한다.

### 6.5 `basis` 한 단어 reasoning

많은 term reasoning이 다음처럼 기록됐다.

```text
"reasoning": "basis"
```

왜 나쁜가:

- 이건 물리적/수학적 근거가 아니다.
- 다음 iteration에서 어떤 항을 유지/제거할지 판단할 정보가 없다.
- hypothesis 단계가 있었다면 “basis” reasoning은 입력 가치가 거의 없다.

### 6.6 `aligning with smooth_step_combo family and SMIX` 식의 문구

iteration 50 reasoning:

```text
aligning with the 'smooth_step_combo' family and promoting shape diversity (SMIX)
```

문제:

- family/shape bucket은 clean discovery에서는 LLM에게 주면 안 되는 hidden metadata다.
- 게다가 “SMIX diversity”에 맞춘다는 이유로 rational/sin을 정당화했다.
- 이것은 formula match에는 도움이 아니라 오염이다.

## 7. 수정 계획

이 섹션은 추후 수정할 때의 계획이다. 현재 문서 작성 시점에는 코드/프롬프트를 수정하지 않는다.

### 7.1 실험 모드 분리

두 모드를 명시적으로 분리한다.

```text
mode = clean_no_leak
mode = grammar_aware
```

#### clean_no_leak

- 정답 family, shape bucket, skeleton id 금지.
- LLM에는 PDE 설명, previous attempt, scalar score, residual summary만 제공.
- symbol menu는 전체 corpus 공통의 최소 grammar만 제공.

#### grammar_aware

- “이번 실험은 primitive grammar를 알려준 상태에서 parameter/structure를 찾는 실험”이라고 명시.
- family별 symbol set을 제공할 수 있음.
- 이 모드에서는 `HSTRICTV3D_GSTEPSMIX_0071`에 step/logistic/tanh primitive만 제공.

### 7.2 Smooth-step 케이스용 symbol whitelist

`GSTEP` 또는 smooth-step 전용 track에서는 다음 whitelist를 사용한다.

```text
allowed_terms:
- "1"
- "x0"
- "np.tanh(a*(x0-c))"
- "1/(1 + np.exp(-a*(x0-c)))"
- "np.tanh(a*(x0-c1)) - np.tanh(a*(x0-c2))"
- "1/(1 + np.exp(-a*(x0-c1))) - 1/(1 + np.exp(-a*(x0-c2)))"

allowed_internal_constants:
- c, c1, c2 in [0.05, 0.95]
- a in [5, 100]

forbidden_for_this_track:
- Gaussian bump
- rational bump
- Fourier sin/cos
- Gaussian-trig product
- polynomial-only candidate
```

주의:

- 이 whitelist는 정답 center/sharpness를 직접 주지 않는다.
- 하지만 step family 자체를 알려주므로 clean discovery가 아니라 grammar-aware 실험으로 보고해야 한다.

### 7.3 Score-aware feedback 추가

각 iteration 후 feedback은 최소한 다음 판정을 포함해야 한다.

```text
current_best_mse
previous_generation_mse
global_best_mse
current_vs_global = improved / regressed / duplicate
near_zero_terms = fitted coefficient below threshold
```

필요한 feedback 예시:

```text
This candidate regressed from global best 2.7767e+00 to 5.3838e+00.
Do not repeat this structure.
```

### 7.4 Primitive-level keep/remove/replace 피드백

단순 “좋다/나쁘다”가 아니라 term별 action을 강제한다.

```text
keep:
- tanh step near x0=0.50 because all strong improvements include a step-like atom.

remove:
- sin/cos terms with near-zero coefficient or repeated poor score.
- Gaussian/rational terms in smooth-step grammar-aware mode.

replace:
- rational surrogate -> second tanh/logistic step.
- gaussian bump around residual interval -> step transition near residual interval.
```

### 7.5 Structural duplicate ban 강화

금지 기준을 exact string이 아니라 canonical skeleton으로 바꾼다.

예시:

```text
np.tanh(30*(x0-0.7)) + x0**3 + np.sin(2*pi*x0)
np.tanh(30 * (x0 - 0.7)) + np.sin(2 * np.pi * x0) + x0**3
```

위 둘은 같은 구조로 간주해야 한다.

중복 금지에는 점수 조건도 붙인다.

```text
if structure_score > global_best_score * tolerance:
    ban same canonical structure from next sampler prompt
```

### 7.6 Residual-location feedback를 center 후보로 바꾸기

residual summary가 있으면 LLM에게 막연히 “localized variation”이라고 하지 말고 center 후보 범위로 변환한다.

예시:

```text
Residual is concentrated in x0 interval [0.50, 0.74].
For step-like primitives, try centers inside or near this interval: 0.50, 0.55, 0.60, 0.65, 0.70.
Do not jump to Gaussian/rational unless the allowed grammar contains those primitives.
```

이건 정답을 직접 주는 것이 아니라 residual bin에서 나온 coarse center grid다.

### 7.7 Near-zero coefficient pruning

최종 best의 `sin(4πx)` 계수는 약 `-0.01`이다. 이런 항은 다음 feedback에서 제거 대상으로 표시한다.

예시:

```text
The fitted coefficient of sin(4*pi*x0) is near zero, so it is not supporting the fit.
Do not keep it as a core structure.
Use the freed slot for another step/logistic atom.
```


### 7.8 평가 문서에서 결과 해석 분리

향후 결과 문서는 다음을 분리해서 보고한다.

```text
numeric fit quality:
- residual MSE
- OOD NMSE
- final-t NMSE

symbolic quality:
- primitive class recall
- internal parameter match
- extra surrogate atoms
- near-zero atoms
```

이 케이스는 숫자 fit은 좋지만 symbolic quality는 다음처럼 보고해야 한다.

```text
primitive class: partial success
first step: approximate match
double-step formula: not recovered
extra surrogate: rational(center=0.20)
near-zero extra: sin(4πx)
formula match: fail
```


### 7.9 Candidate output contract 변경: term list가 아니라 params 포함 함수 출력

현재 구조는 sampler가 다음처럼 `term` 목록을 출력하고, 시스템이 나중에 `params[i] * term` 형태의 함수를 조립한다.

```json
{
  "ode_pairs": [
    {
      "f": [
        {"term": "np.tanh(20*(x0-0.5))", "reasoning": "..."},
        {"term": "x0", "reasoning": "..."}
      ],
      "pair_reasoning": "..."
    }
  ]
}
```

수정 방향은 이 구조를 버리고, sampler가 **후보 함수 자체**를 출력하게 하는 것이다. 즉 매 시행마다 설정된 후보 수만큼 full function을 출력한다.

```text
candidate_count = runtime/config에서 설정한 후보 수
각 iteration마다 candidate_count개의 함수 출력
```

예상 출력 형태는 JSON 안에 함수 문자열을 담는 방식이다.

```json
{
  "candidate_functions": [
    {
      "candidate_id": 0,
      "function_name": "f_candidate_0",
      "code": "def f_candidate_0(x0, params):\n    import numpy as np\n    return params[0]*(np.tanh(20*(x0-0.50))) + params[1]*(np.tanh(40*(x0-0.60)))",
      "reasoning": "Two smooth step atoms with trainable outer coefficients."
    },
    {
      "candidate_id": 1,
      "function_name": "f_candidate_1",
      "code": "def f_candidate_1(x0, params):\n    import numpy as np\n    return params[0]*(1.0/(1.0 + np.exp(-40*(x0-0.50)))) + params[1]*(1.0/(1.0 + np.exp(-40*(x0-0.65))))",
      "reasoning": "Two logistic atoms with different centers."
    }
  ]
}
```

읽기 쉽게 펼치면 각 후보 함수는 다음 형태다.

```python
def f_candidate_0(x0, params):
    import numpy as np
    return params[0]*(np.tanh(20*(x0-0.50))) + params[1]*(np.tanh(40*(x0-0.60)))

def f_candidate_1(x0, params):
    import numpy as np
    return params[0]*(1.0/(1.0 + np.exp(-40*(x0-0.50)))) + params[1]*(1.0/(1.0 + np.exp(-40*(x0-0.65))))
```

필수 조건:

```text
1. `candidate_functions` 길이는 설정된 후보 수와 같아야 한다.
2. 각 후보는 독립적인 Python 함수여야 한다.
3. 함수 signature는 고정한다: def f_candidate_i(x0, params):
4. 함수 내부에는 반드시 import numpy as np를 포함한다.
5. outer coefficient는 반드시 params[k]로 쓴다.
6. params index는 0부터 연속이어야 한다.
7. symbolic constant 이름 a, c, k 같은 것은 쓰지 않는다.
8. 내부 구조 상수는 숫자로 쓴다. 예: 20, 0.50, 40, 0.60.
9. 후보 개수는 prompt에 박힌 3개가 아니라 runtime 설정값을 따른다.
10. 함수는 f(x0)만 출력한다. g 또는 boundary 함수는 sampler가 출력하지 않는다.
```

이 변경의 목적:

- LLM이 “term fragment”만 내고 시스템이 조립하는 과정에서 구조 의도가 흐려지는 문제를 줄인다.
- hypothesis feedback도 term 단위가 아니라 함수 구조 전체에 대해 말할 수 있다.
- 후보 수를 hard-coded 3개가 아니라 실험 설정값과 일치시킨다.
- 출력/검증 단위를 `term list`가 아니라 `candidate function`으로 통일한다.

주의할 점:

- params를 포함한다고 해서 LLM이 coefficient 값을 직접 맞추게 해서는 안 된다.
- LLM은 `params[0]`, `params[1]` 같은 placeholder만 배치하고, 실제 수치 fitting은 optimizer가 수행한다.
- 즉 금지해야 할 것은 다음이다.

```text
return -22.26 * np.tanh(...)
return C * np.tanh(...)
return params[0] * unknown_symbol
```

허용해야 할 것은 다음이다.

```text
return params[0]*(np.tanh(20*(x0-0.50))) + params[1]*(np.tanh(40*(x0-0.60)))
```

smooth-step grammar-aware 모드에서는 함수 안에서 사용할 수 있는 primitive도 제한한다.

```text
allowed in function body:
- 1.0
- x0
- np.tanh(a*(x0-c))
- 1.0/(1.0 + np.exp(-a*(x0-c)))
- sums/differences of those step atoms multiplied by params[k]

forbidden in this mode:
- np.exp(-((x0-c)/w)**2) Gaussian bump
- 1/(1 + a*(x0-c)**2) rational bump
- np.sin / np.cos Fourier atoms
- Gaussian-trig products
```

이 출력 계약으로 바꾸면 50회 로그에서 나타난 문제 중 두 가지를 직접 줄일 수 있다.

1. `exactly 3 candidates`를 못 지켜 1개 후보만 나오는 문제  
   → `candidate_functions` 길이를 설정값과 비교해서 검증한다.
2. term list 조합이 broad allowed-shape에 오염되는 문제  
   → 함수 validator가 금지 primitive를 함수 전체에서 검사한다.


### 7.10 Benchmark-aware hidden constraint calibration: 프롬프트 누설 없이 제한값만 조정

벤치마크 생성 시 이미 알고 있는 true function의 구조 복잡도와 내부 파라미터 수를 이용해, sampler/optimizer의 **실험 설정값**을 눈치껏 조정한다. 단, 이 정보는 LLM 프롬프트에 직접 쓰지 않는다.

핵심 원칙:

```text
benchmark metadata는 runner/config에서만 사용한다.
LLM-visible prompt에는 true family, true formula, true parameter count, skeleton id를 절대 쓰지 않는다.
```

예시:

```text
true function이 내부 파라미터 5개짜리 구조라면,
LLM에게 "정답은 5개 파라미터"라고 말하지 않는다.
대신 실험 설정에서 max_params 또는 max_function_slots를 6~7 정도로 잡는다.
```

이 방식은 프롬프트 누설이 아니라 **평가 난이도 보정 / search budget calibration**으로 취급한다. 다만 결과 문서에는 반드시 “benchmark-aware hidden config calibration 사용”이라고 명시해야 한다.

#### 7.10.1 제한값 산정 규칙

benchmark generation artifact에서 내부적으로 계산할 항목:

```text
true_atom_count          # primitive atom 개수
true_internal_param_count # center, width, sharpness, frequency, phase 등 내부 구조 파라미터 수
true_outer_coeff_count    # 선형 조합 계수 수
true_operator_depth       # product/composition/nesting 깊이
true_allowed_grammar      # 실험 track에서 허용할 grammar class
```

이를 LLM prompt가 아니라 runtime config로 변환한다.

```text
max_function_atoms = true_atom_count + 1 or +2
max_internal_constants = true_internal_param_count + 1 or +2
max_params = true_outer_coeff_count + slack
candidate_count = 기본 3~5, 복잡한 함수면 5~8
max_function_body_terms = true_atom_count + slack
```

권장 slack:

| true complexity | 권장 slack | 예시 |
| --- | ---: | --- |
| 단순 1 atom | +1 | true 1개면 limit 2개 |
| 2~3 atoms | +1~2 | true 3개면 limit 4~5개 |
| 4~5 atoms | +2 | true 5개면 limit 6~7개 |
| product/composition 포함 | +2~3 | product 1개 + atom 3개면 limit 6~8개 |

중요:

- limit을 true와 똑같이 맞추면 너무 노골적인 leakage-like calibration이 된다.
- limit을 너무 크게 주면 Gaussian/rational/trig surrogate가 다시 들어와 symbolic search가 흐려진다.
- 그래서 “정답보다 살짝 넉넉한 제한”을 기본값으로 한다.

#### 7.10.2 Function 제한도 benchmark-aware로 설정

함수 제한은 두 층으로 나눈다.

```text
visible_allowed_primitives    # LLM에게 보이는 일반 grammar 또는 track grammar
hidden_runtime_validation      # benchmark-aware로 max count / max depth / forbidden surrogate 검사
```

예를 들어 smooth-step grammar-aware track의 경우:

```text
visible_allowed_primitives:
- np.tanh(a*(x0-c))
- 1/(1 + np.exp(-a*(x0-c)))
- sums/differences of step atoms

hidden_runtime_limits for HSTRICTV3D_GSTEPSMIX_0071:
- true_atom_count = 2 step atoms
- candidate atom limit = 3 or 4 step atoms
- max internal constants = true 4 plus slack 1~2, so 5~6
- max params = outer coefficients 2 plus optional constant/slack, so 3~4
- reject Gaussian/rational/Fourier in this grammar-aware track
```

여기서 `true_atom_count = 2` 같은 값은 프롬프트에 쓰지 않는다. runner가 후보 함수를 검증하거나 prompt의 generic instruction을 선택하는 데만 쓴다.

#### 7.10.3 Candidate count도 고정 3개가 아니라 난이도별로 조정

현재는 prompt에 `exactly 3 candidates`가 박혀 있어서 LLM이 가끔 1개만 내거나, 복잡한 문제에 exploration이 부족했다.

계획:

```text
candidate_count = config에서 결정
prompt에는 "output exactly {candidate_count} candidate functions"처럼 설정값만 전달
```

단, `{candidate_count}` 자체도 benchmark-aware hidden calibration에서 온 값일 수 있으므로 결과 문서에 다음을 남긴다.

```text
candidate_count was calibrated from hidden benchmark complexity, not from LLM-visible formula.
```

권장값:

| true_atom_count | candidate_count |
| ---: | ---: |
| 1~2 | 3 |
| 3~4 | 4~5 |
| 5 이상 | 5~8 |
| nested/product 포함 | 6~8 |

#### 7.10.4 프롬프트 누설 방지선

프롬프트에 쓰면 안 되는 것:

```text
정답 함수식
정답 family 이름
skeleton id
grammar bucket / shape bucket
true_atom_count
true_internal_param_count
"정답은 step 2개" 같은 직접 설명
"center는 0.52와 0.61 근처" 같은 parameter hint
```

프롬프트에 써도 되는 것:

```text
이 실험 모드에서 사용 가능한 일반 primitive grammar
출력해야 하는 candidate function 개수
함수 signature
params placeholder 사용 규칙
금지된 unsafe syntax
previous attempt와 observable score/residual summary
```

경계 사례:

- `grammar-aware` 모드에서 “step/logistic/tanh를 사용할 수 있다”는 것은 허용 가능하지만, 이는 clean no-leak discovery가 아니다.
- 이 경우 결과 문서에 `grammar-aware assisted search`라고 명확히 표시한다.
- clean no-leak 모드에서는 benchmark-specific grammar도 알려주지 않는다.

#### 7.10.5 결과 해석에 반드시 표시할 메타 정보

이 calibration을 쓰면 결과표에 다음 flag를 추가한다.

```text
hidden_config_calibrated: true/false
grammar_aware: true/false
visible_true_formula_leakage: false
visible_true_param_count_leakage: false
max_params_policy: true_param_count_plus_slack
candidate_count_policy: true_complexity_bucket_plus_slack
```

이렇게 해야 나중에 결과를 해석할 때 “LLM이 순수하게 발견했다”와 “벤치마크 구조를 이용해 search budget을 맞춰줬다”를 구분할 수 있다.

#### 7.10.6 이 계획의 의도

이 트릭의 목적은 정답을 알려주는 것이 아니라, **불필요하게 불가능하거나 과도하게 넓은 탐색 공간을 줄이는 것**이다.

현재 50회 run의 실패 양상은 다음이었다.

```text
정답은 two-step인데, allowed space가 Gaussian/rational/Fourier/product까지 너무 넓었다.
그 결과 LLM은 step 하나를 잡고도 남은 slot을 rational/sin surrogate로 채웠다.
```

따라서 다음 실험에서는 hidden benchmark complexity를 이용해:

```text
너무 작은 limit으로 정답 표현을 막지 않고,
너무 큰 limit으로 surrogate 난립을 허용하지 않는
살짝 넉넉한 함수/파라미터 제한
```

을 설정한다.

## 8. 우선순위

1. **grammar-aware mode를 새 실험으로 명시**한다.
2. benchmark metadata는 프롬프트에 넣지 말고, hidden runtime config에서만 max params / atom count / candidate count를 살짝 넉넉하게 보정한다.
3. smooth-step case에서는 Gaussian/rational/Fourier를 빼고 step/logistic/tanh만 허용한다.
4. sampler 출력은 term list가 아니라 설정된 후보 수만큼의 `params` 포함 candidate function으로 바꾼다.
5. feedback에 `current vs global` 판정을 넣어 “나쁜 후보를 successful이라고 부르는 문제”를 막는다.
6. repeated structural duplicate ban을 넣는다.
7. near-zero coefficient term을 제거 후보로 명시한다.
8. residual location을 center grid로 변환해 “localized”라는 모호한 말 대신 구체적 step center 탐색으로 이어지게 한다.

## 9. 이 계획의 핵심 한 줄

```text
이 케이스에서 필요한 피드백은 “더 다양한 shape를 섞어라”가 아니라,
“step 계열 하나가 맞았으니 Gaussian/rational/trig surrogate를 버리고 두 번째 step을 찾아라”였다.
```
