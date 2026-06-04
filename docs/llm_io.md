# LLM의 입력과 출력

LLM은 **forcing $f(x)$ 의 항만** 제안한다. 경계상수 $g$ 는 **상수**라서 LLM이 제안하지
않는다 — 시스템이 자동으로 하나의 값으로 맞춘다. 계수도 LLM이 만들지 않는다(시스템이 각
항에 학습 계수를 붙여 최적화). 항 안의 공간변수는 `x0`(∈[0,1]).

> ※ 이 문서는 의도하는 입출력 설계를 적는다. 코드 정합은 다음 단계.

---

## 허용 개수 (제약)

| 항목 | 값 |
|---|---|
| 한 번 호출에 받는 후보 수 | **3** |
| **f 의 항 개수** | **최대 5개** (초과 시 후보 폐기) |
| **g** | LLM이 제안 안 함 — **상수**(시스템이 자동으로 한 값 적합) |
| 항당 자동 계수 | 각 항 앞에 1개 |
| 상수항 자동추가 | **없음** (필요하면 `"1"` 을 직접 제안) |

---

## 입력 프롬프트 (전문, 생략 없음)

매 반복에서 LLM에 보내는 프롬프트는 다음과 같다. **직전 결과**(f의 항·계수, g의 값, 그리고
각 MSE)를 반드시 포함한다 — 1회차에는 `[Previous Attempt]` 블록만 빠진다.

```text
You are discovering the UNKNOWN forcing term of a KNOWN PDE.

# System
Known 1D heat equation (spatial x0 in [0, 1]):
    u_t = 0.01*u_xx + 0.03*u + 0.02*f(x0)
Known Robin boundary at both ends:  1.0*u_x + 1.0*u = g

Find the forcing f(x0). The boundary constant g is fit automatically (a single
number) — you do NOT propose g.

[Previous Attempt (Optimized Coefficients + MSE)]
f = 0.5500*np.sin(np.pi*x0) + 1.2600*np.cos(np.pi*x0)   (MSE: 1.200000e-01)
g = 1.3900                                              (MSE: 2.300000e-03)

# Rules
- Propose terms for f ONLY (g is a constant, found automatically).
- Terms WITHOUT coefficients; the system attaches a trainable coefficient to each term.
  Correct: "np.sin(np.pi*x0)", "1".  Wrong: "params[0]*x0", "C*x0", "0.5*x0".
- At most 5 terms. The spatial variable is x0 (in [0, 1]). Use `import numpy as np`
  and numeric constants only (e.g. np.pi); no undefined symbols.
- No constant is added automatically — include "1" only if you want a constant.
- Give a one-line reasoning per term, and differ from the previous attempt.

# Example
f: ["np.sin(np.pi*x0)", "np.cos(np.pi*x0)"]
```

직전 결과 블록의 의미:
- `f = ...` : 직전 세대 베스트 forcing — **항과 최적화된 계수**까지.
- `g = ...` : 직전 세대 베스트 **경계상수 값**.
- `(MSE: ...)` : 각각의 학습 MSE (f는 forcing 타깃, g는 경계 타깃에 대한 값).

---

## 출력 (구조화 JSON)

LLM은 **f 의 항만** 채운다. 후보 **3개**가 들어오고, 각 후보는 f의 항 목록(+이유)과
설계 이유로 이루어진다(g 는 출력에 없다 — 시스템이 상수로 적합).

```json
{
  "candidates": [
    {
      "f": [
        {"term": "np.sin(np.pi*x0)",   "reasoning": "기본 주파수 성분"},
        {"term": "np.cos(np.pi*x0)",   "reasoning": "기본 주파수 위상"},
        {"term": "np.sin(2*np.pi*x0)", "reasoning": "2차 고조파"}
      ],
      "reasoning": "저차 Fourier 가설"
    },
    {
      "f": [
        {"term": "np.cos(np.pi*x0)",   "reasoning": "코사인 지배 가설"},
        {"term": "np.cos(2*np.pi*x0)", "reasoning": "2차 코사인"}
      ],
      "reasoning": "코사인 위주"
    },
    {
      "f": [
        {"term": "np.sin(np.pi*x0)",   "reasoning": "사인 기본"},
        {"term": "np.sin(3*np.pi*x0)", "reasoning": "3차 사인"},
        {"term": "np.cos(3*np.pi*x0)", "reasoning": "3차 코사인"}
      ],
      "reasoning": "홀수 고조파 탐색"
    }
  ]
}
```

필드:
- `candidates[i].f` : forcing $f$ 의 **항 목록**(최대 5개).
  - `term` (str): 계수 없는 수식 (예: `"np.sin(np.pi*x0)"`).
  - `reasoning` (str): 그 항을 제안한 이유.
- `candidates[i].reasoning` (str): 후보 전체 설계 이유.

---

## 항 → params 변환 (시스템이 자동)

LLM은 계수 없이 항만 준다. 시스템이 각 항 앞에 `params[k]` 를 붙여 함수로 만든다
(상수항 자동추가 없음 — 항 $m$ 개 → params $m$ 개):

```text
f: ["np.sin(np.pi*x0)", "np.cos(np.pi*x0)"]
        │  utils.terms_to_function_code
        ▼
def x0_t(x0, x1, params):
    return (params[0]*np.sin(np.pi*x0)) + (params[1]*np.cos(np.pi*x0))

g (상수):   ->   def x1_t(x0, x1, params): return (params[0]*(1))
```

그다음 최적화기가 `params`(=계수)를 데이터에 맞춘다. 예: `params[0]=0.55, params[1]=1.26`
(f), g의 `params[0]=1.39`. 이 **최적화된 값**이 다음 반복 프롬프트의 `[Previous Attempt]`
블록에 숫자로 들어간다.

---

## 그다음 (LLM이 하지 않는 것)

- **계수**: 시스템이 각 항에 `params[k]` 를 붙이고 최적화기가 맞춘다.
- **g**: 시스템이 경계 데이터에서 상수 하나로 적합한다(LLM 무관).
- **채점·선택**: 코드가 한다(→ `evaluation.md`).

즉 LLM의 역할은 **"어떤 항들로 f(x)를 구성할지"** 제안까지. f의 계수·g·채점·선택은 전부
수치 코드가 담당한다.
