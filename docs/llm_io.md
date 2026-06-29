# LLM의 입력과 출력

LLM은 **forcing $f(x)$ 후보 함수의 RHS expression** 을 제안한다. 경계상수 $g$ 는 LLM이
제안하지 않고 시스템이 자동으로 하나의 상수로 맞춘다. LLM은 실제 계수값을 정하지 않는다.
대신 `params[k]` 를 **학습 가능한 placeholder** 로 사용하고, optimizer가 그 값을 데이터에 맞춘다.

PDE 문맥은 LLM에게 알려준다. 예를 들어 heat 문제에서는
`u_t = alpha*u_xx + beta*u + gamma*f(x0)` 형태, Robin 경계조건
`s*u_x + lambda*u = g`, 관측 시간구간, OOD rollout 구간, 그리고 초기조건이 제공 trajectory의
`t=0` 상태로 고정된다는 점을 설명한다. 단, LLM이 맞추는 대상은 `f(x0)` 자체이며
`gamma*f(x0)`가 아니다. `gamma`는 evaluator/solver가 자동으로 곱한다.

---

## 허용 개수와 런타임 설정

| 항목 | 값 |
|---|---|
| 한 번 호출에 받는 후보 수 | 런타임 `candidate_count` / `num_equations` 값 |
| f 후보 형식 | RHS expression 문자열 |
| g | LLM이 제안 안 함 — 시스템이 자동으로 상수 적합 |
| 계수 | `params[k]` placeholder로 표시, 실제 값은 optimizer가 학습 |
| 후보당 params 수 | 런타임 `max_params` 이하 |

`candidate_count` 같은 값은 프롬프트에 하드코딩하지 않는다. 사용자가 config/CLI에서 값을 바꾸면
프롬프트와 structured schema가 같은 값으로 자동 갱신되어야 한다.

---

## 입력 프롬프트 핵심 계약

프롬프트는 다음 원칙을 반드시 지킨다.

```text
- Each candidate is one whole-function hypothesis for f(x0).
- Return RHS expression only: no def, no import, no return, no assignment.
- Use params[k] as trainable placeholders. The optimizer learns their numeric values.
- Use consecutive params indices starting at params[0].
- Use only x0 for f. Variables x1 and above do not exist for f.
- Find f(x0) itself, not gamma*f(x0); the known gamma coefficient is applied by the evaluator/solver.
- g is a single fitted Robin boundary scalar, not a sampler target.
- Use params[k] only as outer trainable coefficients. Frequency, center, width,
  phase, exponent, and denominator constants must be numeric literals or `np.pi`.
- Allowed primitives are intentionally explicit: `x0`, numeric constants,
  `np.pi`, `np.sin`, `np.cos`, `np.exp`, `np.tanh`, `np.sqrt`, `np.abs`, and
  operators `+ - * / **`.
- Best Attempt So Far, Previous Attempt, scalar scores, and hypothesis feedback are observable evidence.
- Use Best Attempt So Far as the performance anchor and Previous Attempt as most recent structural evidence.
- Change mathematical structure when evidence shows weakness; do not only retune numbers.
```

반복 2회차 이후처럼 기록이 있을 때 프롬프트에는 둘 다 들어간다.

```text
[Best Attempt So Far (Optimized Params + MSE)]
f = ...
g = ...

[Previous Attempt (Optimized Params + MSE)]
f = ...
g = ...

[How to use these results]
- Treat the Best Attempt So Far as the performance anchor to improve upon.
- Treat the Previous Attempt as immediate evidence about the most recent structural change.
- If the Previous Attempt is worse than the Best Attempt So Far, do not treat it as successful; identify the structural change that regressed.
- The reported g line is the fitted scalar Robin boundary constant, not a sampler target; use it only as boundary-fit diagnostic evidence while proposing f.
```

`Best Attempt So Far`는 지금까지의 전역 최고 결과이고, `Previous Attempt`는 직전 generation에서 실제로
시도된 결과다. 둘 다 optimizer가 맞춘 params와 MSE만 보여주며 정답 formula나 benchmark metadata는
넣지 않는다.

반드시 제거해야 하는 옛 표현:

```text
WITHOUT coefficients
system attaches coefficients
params[0]*x0 is incorrect
term_list
basis terms only
exactly 3 candidates   # 고정 숫자 하드코딩 금지
```

hidden metadata 누설도 금지한다.

```text
problem id
true formula
candidate family
grammar bucket
shape bucket
broad family-prior words such as Gaussian/RBF/wave-packet
```

---

## Correct / Incorrect 예시

Correct RHS expression:

```python
params[0]*(x0) + params[1]*(np.tanh(20*(x0-0.5)))
```

Correct internal constants:

```python
params[0]*(np.sin(2*np.pi*x0))
params[0]*(np.tanh(20*(x0-0.5)))
params[0]*(x0*(1-x0)*np.sin(2*np.pi*x0))
```

여기서 `20`, `0.5`, `2`, `np.pi` 는 구조를 정하는 내부 상수다. 바깥쪽 학습 계수는
`params[k]` 로 둔다.

곱 구조가 필요해 보이면 관련 component들을 따로 더하는 것보다 하나의 product component로 내는 것이
더 적절할 수 있다. 단, 이 판단은 Best/Previous attempt와 점수 같은 관측 evidence에서 나와야 한다.

```python
params[0]*(x0*(1-x0)*np.sin(2*np.pi*x0))
```

Incorrect:

```python
x0 + np.tanh(20*(x0-0.5))
```

이 식은 trainable `params[k]` placeholder 없이 component를 더했기 때문에 잘못된 출력이다.

Incorrect:

```python
-22.3*np.tanh(20*(x0-0.5)) + 9.9*x0
```

이 식은 LLM이 fitted coefficient 숫자를 직접 정했기 때문에 잘못된 출력이다. 실제 계수값은 optimizer가
학습해야 한다.

Incorrect:

```python
params[0]*np.sin(params[1]*np.pi*x0)
```

이 식은 `params[1]`을 내부 frequency로 사용했기 때문에 잘못된 출력이다. `params[k]`는 바깥쪽
계수 placeholder로만 써야 한다.

Incorrect:

```python
params[0]*np.exp(-((x0-params[1])/params[2])**2)
```

이 식은 내부 shape의 center/width를 `params`로 학습시키므로 잘못된 출력이다. `np.exp` 같은 허용
primitive를 쓰더라도 center/width는 LLM이 제안한 숫자 상수여야 한다.

Incorrect:

```python
params[0]*(np.exp(-((x0-0.5)/0.1)**2) + x0**2)
```

이 식은 서로 다른 additive basis 두 개를 하나의 `params[0]` 계수 아래 숨겼기 때문에 잘못된 출력이다.
다음처럼 분리해야 한다.

```python
params[0]*(np.exp(-((x0-0.5)/0.1)**2)) + params[1]*(x0**2)
```

Incorrect:

```python
params[0]*env*(params[1]*np.sin(8*np.pi*x0) + params[2]*np.cos(8*np.pi*x0))
```

이 식은 곱으로 묶인 basis 내부에 다시 `params`를 넣었기 때문에 잘못된 출력이다. 같은 보조 factor를
공유하더라도 sin/cos factor는 각각 바깥 계수를 따로 갖는 additive component로 분리해야 한다.

Correct:

```python
params[0]*(env*np.sin(8*np.pi*x0)) + params[1]*(env*np.cos(8*np.pi*x0))
```

후보 다양성 규칙도 프롬프트에 들어간다. 후보 수가 3개 이상이면 적어도 하나는 세 개의 간단한 허용
factor를 곱한 product 형태를 포함한다. 단, 특정 benchmark family 이름이나 정답과 닮은 skeleton을
직접 지정하지 않는다. 예:

```python
params[0]*(x0*(1-x0)*np.sin(2*np.pi*x0))
```

---

## 출력 JSON

LLM은 후보마다 `f.expression` 하나를 낸다. `f.expression`은 RHS expression이다.

```json
{
  "ode_pairs": [
    {
      "f": {
        "expression": "params[0]*(x0) + params[1]*(np.tanh(20*(x0-0.5)))",
        "reasoning": "A linear trend plus one smooth transition is a whole-function hypothesis for f(x0)."
      },
      "pair_reasoning": "Uses observable previous-attempt evidence to change structure."
    }
  ]
}
```

필드:

- `ode_pairs`: 후보 목록. 길이는 런타임 `candidate_count`와 맞아야 한다.
- `ode_pairs[i].f.expression`: $f(x0)$ 후보의 RHS expression.
- `ode_pairs[i].f.reasoning`: 해당 함수 가설의 이유.
- `ode_pairs[i].pair_reasoning`: 후보 전체 설계 이유.

---

## 선택적 이미지 입력

기본 Sampler 입력은 텍스트 프롬프트 하나지만, 멀티모달 실험을 위해 같은 sampler call에 이미지를
붙일 수 있다. CLI에서는 `--sampler_image` 또는 `--sampler-image`를 반복해서 전달한다.

현재 1차 멀티모달 smoke의 canonical 이미지 입력은 **train 구간 observed `u(t,x0)` heatmap** 이다.
이미지는 실행 중 자동으로 찾지 않는다. 먼저 benchmark 이미지들을 `data/` 아래에 미리 생성한 뒤,
실행할 때 그 PNG 경로를 명시적으로 붙인다.

```bash
python gen_data/generate_multimodal_sampler_images.py --overwrite
```

기본 출력 위치:

```text
data/benchmarks/multimodal_sampler_images/legacy_2d_train_heatmaps/
  ID_01_train_u_heatmap.png
  ID_02_train_u_heatmap.png
  WAVE_001_train_u_heatmap.png
  ...
  manifest.csv
  manifest.json
```

이 smoke set은 로컬 legacy raw grids인 `data/2D/ID_01.csv`, `ID_02.csv`,
`WAVE_001.csv` … `WAVE_005.csv` 에서 만든다. `_ood.csv` 는 이미지에 넣지 않는다.
SR target CSV의 `x*_t` 컬럼, true formula, candidate family, grammar/shape bucket 같은 hidden
metadata도 이미지에 넣지 않는다.

`manifest.csv` / `manifest.json` 은 **asset-generation provenance** 다. 각 행은 최소한
`source_csv`, `image_path`, `split`, grid bounds (`t_min`, `t_max`, `x_min`, `x_max`),
`u_min`, `u_max`, `renderer`, `llm_visible_contents` 를 남긴다. JSON manifest의
`non_leakage_contract` 는 이미지가 raw `data/2D/<problem>.csv` 에서만 만들어졌고 true formula,
candidate-family label, shape metadata, f-target curve를 포함하지 않는다는 점을 명시한다. 이 manifest는
아래 자동 feedback 모드의 runtime provenance와 구분한다.

```bash
python main.py \
  --problem_name ID_01 \
  --evolution_num 1 \
  --sampler_model_name <vision-capable-openrouter-model> \
  --sampler_image data/benchmarks/multimodal_sampler_images/legacy_2d_train_heatmaps/ID_01_train_u_heatmap.png
```

허용 입력:

- 로컬 `PNG`, `JPEG`, `GIF`, `WebP` 파일
- `http(s)` 이미지 URL
- `data:image/...` URL

로컬 파일은 내부에서 base64 `data:image/...` URL로 변환되어 텍스트 content block 뒤에
`image_url` content block으로 붙는다. 기존 텍스트-only 실행은 `--sampler_image`를 주지 않으면
동일하게 유지된다.

주의:

- 모델이 vision 입력과 현재 JSON/structured-output 계약을 둘 다 처리할 수 있어야 한다.
- 이미지는 LLM이 볼 수 있는 추가 관측 evidence일 뿐이며, hidden metadata/true formula 누설 금지
  원칙은 그대로 유지된다.
- 자동 benchmark-image lookup flag는 없다. 문제명에서 이미지를 추론하지 말고, 항상
  `--sampler_image <png>` 로 명시한다.
- 이 단계의 완료 기준은 offline smoke다. 이미지 생성, sampler payload 연결, text-only regression
  검증은 포함하지만 live LLM 성능 비교나 과학적 결론은 포함하지 않는다.


---

## 자동 sampler feedback 이미지 모드

`--sampler_image`는 사용자가 직접 지정한 정적 이미지 입력이다. 별도로, 최신 strict sampler
실험은 실행 중 관측/피드백 이미지를 만들어 sampler call에 붙이는 자동 feedback 모드를 사용할 수
있다. 이 모드는 기본값이 text-only이도록 **명시적으로 opt-in** 해야 한다.

```bash
python main.py \
  --problem_name ID_01 \
  --evolution_num 2 \
  --sampler_image data/benchmarks/multimodal_sampler_images/legacy_2d_train_heatmaps/ID_01_train_u_heatmap.png \
  --sampler_feedback_image_mode best_f_xt_heatmap
```

계약:

- 이 섹션은 자동 feedback 이미지 모드의 I/O 계약이다. 해당 CLI flag와 동적 payload builder가
  포함된 실행에서만 사용할 수 있으며, 코드가 아직 병합되지 않은 build에서는 정적 `--sampler_image`
  경로로 smoke를 검증한다.
- 기본 실행은 자동 feedback 이미지를 만들거나 첨부하지 않는다.
- `--sampler_feedback_image_mode best_f_plot`를 명시하면 1D candidate-derived `f(x0)` plot을
  첨부한다. `--sampler_feedback_image_mode best_f_xt_heatmap`를 명시하면 train `(t,x0)` grid 위의
  candidate-derived `f(t,x0)`-style heatmap을 첨부한다.
- 1회차 observed `u(t,x0)` 이미지는 자동 추정하지 않는다. 실험 재현성을 위해 pre-generated
  train heatmap을 `--sampler_image <path-or-url>` 로 명시해야 하며, 빠뜨리면 실행이 fail-fast 한다.
  이 정적 이미지는 사용자가 넘긴 그대로 모든 sampler call에 붙고, feedback 이미지는 현재 run의
  상태에서 생성된다.
- 1회차 sampler call에는 train 구간 observed `u(t,x0)` 이미지처럼 관측 가능한 데이터만 들어간다.
  아직 최적화된 previous/best attempt가 없으므로 자동 best-f feedback 이미지는 넣지 않는다.
- 2회차 이후 sampler call에는 observed `u(t,x0)`에 더해 현재까지의 best optimized `f` visual을
  넣을 수 있다. `best_f_xt_heatmap`은 현재 run의 best candidate code/params를 train `(t,x0)` grid에
  평가해서 만든 2D 시각화다. 현재 SR 모델 class는 여전히 `f(x0)`이므로, 후보가 `x1/t`를 사용하지
  않으면 heatmap은 t 방향으로 상수처럼 보일 수 있다. 이는 true `f(x,t)` 복원 주장이 아니라 현재
  `f(x0)` 후보를 2D grid 위에 표시한 feedback representation이다.
- strict-v2/v3 custom sampler 경로도 같은 동적 payload builder를 사용해야 한다. 프롬프트 text,
  정적 sampler images, 자동 feedback images가 서로 다른 코드 경로에서 따로 조립되면 회귀 위험이
  커진다.

자동 feedback artifact는 run logs 아래에 저장되어야 하며, 이미지와 함께 **runtime provenance** 를
남겨야 한다. 이는 위의 pre-generated asset manifest와 다르다. runtime provenance는 특정 sampler call에
실제로 어떤 text prompt와 어떤 이미지 evidence가 전달됐는지 재현하기 위한 기록이며, 최소한 다음을
기록한다.

| 필드 | 의미 |
|---|---|
| `sampler_feedback_image_mode` | 실행에 사용한 feedback mode, 예: `best_f_plot`, `best_f_xt_heatmap` |
| `sampler_prompt_sent` | 이미지와 함께 실제 sampler에 전달한 텍스트 프롬프트 |
| `iteration` | 현재 sampler iteration |
| `sampler_attached_images` | 실제 첨부 이미지와 feedback 생략 이벤트의 non-base64 provenance 배열 |
| `source_iteration_per_dim` | 각 이미지 차원/패널이 어느 iteration의 관측 또는 best attempt에서 왔는지 |
| `images` | 생성/첨부한 이미지 경로와 역할, 예: `observed_u`, `best_f_plot`, `best_f_xt_heatmap` |
| `best_attempt` | best plot이 있을 때 해당 optimized expression/score를 식별할 수 있는 요약 |
| `status` | best-f feedback 생성을 요청했지만 best attempt/rendering이 없으면 `omitted` 로 기록 |
| `reason` | `status=omitted` 일 때 `missing_best_ode_system`, `missing_forcing_col`, `render_error` 등 |

주의:

- feedback 이미지에는 true formula, problem id에서 유도되는 family label, grammar/shape bucket,
  후보 family 같은 hidden metadata를 넣지 않는다.
- 이미지 payload 자체를 iteration JSON에 base64로 넣지 않는다. JSON에는 path, source, MIME, bytes,
  source score/iteration 같은 provenance만 넣는다.
- `best_f_plot` / `best_f_xt_heatmap`가 fail-safe로 생략되어도 성공처럼 숨기지 않고 `sampler_attached_images`와
  `sampler_feedback_images/manifest.json`에 `status=omitted` 이벤트를 남긴다.
- matplotlib이 없는 환경에서도 실행이 깨지면 안 된다. PNG fallback은 dependency-free로 동작하거나,
  최소한 이미지 생성 실패가 text-only sampler 실행을 막지 않으면서 omission provenance를 남겨야 한다.
- 이 모드는 LLM에 더 많은 관측 evidence를 주기 위한 I/O 옵션이다. 성능 개선 여부는 별도 실험으로
  검증해야 하며, docs/verification 단계에서는 prompt payload, provenance, fallback, strict runner의
  공통 payload helper 사용 여부, 기존 text-only 회귀 여부를 확인한다.

---

## RHS → 함수 코드 변환

시스템은 LLM이 낸 RHS expression을 optimizer가 실행할 수 있는 함수로 감싼다.

```text
params[0]*(x0) + params[1]*(np.tanh(20*(x0-0.5)))
        │  utils.params_rhs_to_function_code
        ▼
def x0_t(x0, x1, params):
    import numpy as np
    return params[0]*(x0) + params[1]*(np.tanh(20*(x0-0.5)))
```

그 다음 optimizer가 `params[0]`, `params[1]` 값을 학습한다. 경계상수 `g`는 별도 LLM 출력 없이
시스템이 자동으로 상수 함수로 적합한다.

---

## 검증 규칙

parser는 최소한 다음을 검사한다.

- RHS expression만 허용한다. `def`, `import`, `return`, assignment는 금지.
- `x0`만 허용한다. `x1`, `u` 등은 금지.
- `params` index는 `params[0]`부터 연속이어야 한다.
- 각 additive function component는 `params[k]`를 포함해야 한다.
- 각 additive component는 정확히 하나의 바깥쪽 `params[k]` coefficient를 가져야 한다.
- `params[k]`를 함수 인자, 지수, 분모, 주파수, center, width, phase 자리에 넣으면 거부한다.
- `np.<allowed_function>`과 `np.pi`만 허용한다.
- `g`, `k`, `lambda` 같은 symbolic constant는 금지.
- hidden metadata나 true formula는 프롬프트에 넣지 않는다.

---

## LLM이 하지 않는 것

- 실제 계수값 결정: optimizer가 한다.
- `g` 제안: 시스템이 자동으로 맞춘다.
- 채점·선택: 코드가 한다.
- 전체 함수 wrapper 작성: 시스템이 RHS를 감싸서 만든다.
