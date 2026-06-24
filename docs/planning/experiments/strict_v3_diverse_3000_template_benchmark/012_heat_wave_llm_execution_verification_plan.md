# 012 Heat/Wave LLM 실행 검증 및 수치 근사 확인 계획

작성일: 2026-06-17

## 목적

Heat Equation LLM 실험을 우선 오류 없이 재현 가능한 상태로 만들고, 그 전에 필요한 데이터 생성 조건과 수치 근사 방식을 확인해 공유한다. 가능하면 동일한 검증 루프를 Wave Equation에도 확장한다.

## 요청 사항 원문 기준 작업 목록

1. Heat Equation 실험에 사용된 초기 조건(Initial Condition)이 Robin 경계 조건을 만족하는지 확인한다.
2. Heat Equation 초기 조건이 어떤 랜덤 세팅으로 생성되었는지 확인해 공유한다.
3. LLM 실험 코드에서 미분값이 정확히 어떤 수치 근사 방식으로 계산되는지 파악해 정리하고 공유한다.
4. 정보 누설이 있는 프롬프트를 사용해서라도 LLM 실험 코드가 오류 없이 실행되는 것을 우선 확인하고 결과를 공유한다.
5. 가능하면 Wave Equation에 대해서도 동일한 LLM 실험을 진행한다.

## 코드 기준 시작점

### 데이터/초기조건 생성

- `gen_data/generate_strict_benchmarks.py:83-92`: `RuntimeCase`가 `attempt_seed`, `g`, `ic_seed`, `ic_amp`, `ic_modes`를 보관한다.
- `gen_data/generate_strict_benchmarks.py:1037-1066`: 런타임 케이스 생성 시 `g ~ U(-2.5, 2.5)`, `ic_seed`, `ic_amp ~ U(0.08, 0.45)`, `ic_modes ~ randint(6, 18)`를 설정한다. 후보 메타데이터에 `strict_runtime`이 있으면 그 값을 우선 사용한다.
- `gen_data/generate_strict_benchmarks.py:1340-1351`: Heat/Wave 공통 시도에서 `random_ic_robin(...)`으로 초기 조건을 생성하고, 같은 `u0`를 forced solve와 zero-forcing counterfactual에 사용한다.
- `gen_data/generate_wave_benchmark.py:68-116`: `random_ic_robin`은 cosine mode random field를 만든 뒤 선형+이차 보정항을 더해 양끝 Robin 조건을 맞추도록 설계되어 있다.
- `gen_data/strict_heat_adapter.py:200-218`: Heat 전용 초기조건 생성도 동일한 `random_ic_robin`을 호출한다.

### Robin 조건/수치미분 근사

- `gen_data/generate_wave_benchmark.py:119-129`: boundary node는 2차 one-sided Robin derivative 식으로 갱신된다.
- `gen_data/strict_heat_adapter.py:141-160`: Heat solver도 2차 one-sided Robin derivative로 boundary node를 설정한다.
- `gen_data/strict_heat_adapter.py:163-178`: Heat의 solver trace는 interior `u_xx = (u[i+1] - 2u[i] + u[i-1]) / dx^2`, boundary `u_xx[0]=u_xx[1]`, `u_xx[-1]=u_xx[-2]`, 그리고 PDE RHS에서 `u_t`를 계산한다.
- `gen_data/strict_heat_adapter.py:332-349`: Heat time stepping은 explicit Euler이고, 매 substep마다 Robin boundary를 다시 적용한다.
- `gen_data/generate_strict_benchmarks.py:1088-1104`: Wave trace는 leapfrog update에 쓰는 동일 stencil로 `u_tt`, `u_xx`를 기록한다.
- `gen_data/generate_strict_benchmarks.py:1107-1243`: Wave solve는 explicit leapfrog이며, 매 step마다 Robin boundary를 적용하고 `u_tt/u_xx/g_left/g_right` trace를 저장한다.
- `gen_data/generate_strict_benchmarks.py:989-1034`: SR CSV는 solver-captured derivative와 Robin trace에서 생성되며, 저장된 `t,x,u` grid를 사후 finite difference 하지 않는다고 명시되어 있다.
- `experiments/02_strict_v2_llm_method_validation/weak_form_pilot.py:111-122`: 별도 weak-form pilot은 boundary `u_x`에 2차 one-sided 차분, time derivative에 heat central time difference `(u[t+1]-u[t-1])/(2dt)`, wave central second time difference `(u[t+1]-2u[t]+u[t-1])/dt^2`를 쓴다.
- `experiments/02_strict_v2_llm_method_validation/weak_form_pilot.py:136-154`: weak-form basis 미분은 `np.gradient(..., edge_order=2)`와 trapezoid 적분을 사용한다.

### LLM 실행 코드

- `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py:136-186`: strict_v3용 LLM-visible description 생성. 문제 id/hidden generator metadata를 의도적으로 숨긴다.
- `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py:189-258`: 현재 no-leak/observable prompt 생성부.
- `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py:1122-1165`: 실제 LLM iterative SR 실행 루프. 실행 결과는 per-problem JSON, `rows.json`, `summary.json`으로 저장된다.
- `experiments/03_strict_v3_diverse_3000_template_benchmark/heat_llm_top_effect_runner.py:897-940`: live prompt leakage/pollution accounting을 저장한다.
- `experiments/03_strict_v3_diverse_3000_template_benchmark/README.md:205-238`: 현재 dry-run/live smoke 재현 명령의 기준 예시.

## 실행 계획

### 1단계 — Heat 초기조건 Robin 만족 여부 확인

1. `data/benchmarks/strict_v3_diverse_300x2/heat/json/*.json`에서 대상 Heat case의 `generation.ic_seed`, `generation.ic_amp`, `generation.ic_modes`, `parameters.g_left`, `parameters.g_right`, Robin 계수를 읽는다.
2. 동일 grid와 동일 setting으로 `random_ic_robin`을 재생성한다.
3. 초기조건 `u0`에 대해 다음 값을 직접 계산한다.
   - left: `s_left * (-3u[0] + 4u[1] - u[2]) / (2dx) + lambda_left * u[0]`
   - right: `s_right * (3u[-1] - 4u[-2] + u[-3]) / (2dx) + lambda_right * u[-1]`
4. 계산값이 metadata의 `g_left/g_right`와 일치하는지 오차를 보고한다.
5. 공유 결과에는 최소한 `problem`, `ic_seed`, `ic_amp`, `ic_modes`, `g`, `left_robin`, `right_robin`, `abs_error_left/right`를 포함한다.

수용 기준:

- 대표 Heat case 1개 이상에 대해 Robin residual이 수치 오차 수준임을 보인다.
- 가능하면 LLM 실험 대상 top case 전체에 대해 CSV/JSON 요약을 만든다.

### 2단계 — Heat 초기조건 랜덤 세팅 출처 정리

1. 각 case metadata의 `generation` 블록에서 `attempt_seed`, `ic_seed`, `ic_amp`, `ic_modes`를 추출한다.
2. `make_runtime_case`의 fallback random policy와 `strict_runtime` override 여부를 구분한다.
3. 공유 문서에 다음을 명확히 쓴다.
   - 초기조건은 Fourier/cosine random mode field + quadratic correction으로 생성됨.
   - random seed는 case별 `ic_seed`.
   - mode 개수는 `ic_modes`, amplitude scale은 `ic_amp`.
   - 같은 초기조건이 forced solve와 zero-forcing counterfactual에 공통 사용됨.

수용 기준:

- “어떤 랜덤 세팅으로 생성되었는지”가 case별 값과 코드 생성 규칙 둘 다로 설명된다.

### 3단계 — LLM 실험 코드의 미분값/수치근사 방식 정리

정리 범위를 둘로 나눈다.

1. **Strict benchmark SR CSV / LLM residual evaluator 입력 데이터**
   - `generate_strict_benchmarks.py`의 solver trace 기반 derivative 사용 여부 확인.
   - Heat: solver 내부 PDE RHS에서 `u_t`, central second spatial stencil에서 `u_xx` 저장.
   - Wave: leapfrog RHS에서 `u_tt`, central second spatial stencil에서 `u_xx` 저장.
   - 저장된 grid를 사후 time finite difference 하지 않는다는 점을 명시.
2. **Weak-form pilot 또는 보조 분석 코드**
   - `weak_form_pilot.py`의 central time difference / second time difference / `np.gradient(edge_order=2)` / trapezoid 적분 방식을 별도 표로 정리.

수용 기준:

- Heat LLM 실행 경로와 weak-form 보조 경로가 혼동되지 않게 분리되어 있다.
- 각 수치 근사식이 수식 또는 코드 수준으로 설명되어 있다.

### 4단계 — 정보 누설 프롬프트라도 LLM 실행 성공 우선 확인

목표는 “최종 공정성 평가”가 아니라 “코드 경로가 실제 API/파서/optimizer/report까지 오류 없이 돈다”는 smoke 확인이다.

1. 기존 `observable_v1` no-leak prompt로 실패한다면, 임시 leaky diagnostic prompt variant를 허용한다.
2. leaky prompt는 다음을 노출할 수 있다.
   - true forcing expression 또는 candidate family hint
   - 생성 metadata 일부
   - 정답에 가까운 basis 구조 힌트
3. 단, 산출물에는 반드시 다음 라벨을 붙인다.
   - `diagnostic_only: true`
   - `prompt_leakage_allowed: true`
   - `not_for_fair_symbolic_recovery_claim: true`
4. 출력 위치는 `results/experiments/strict_v3_diverse_3000_template_benchmark/012_llm_execution_smoke/`로 둔다.
5. 우선 Heat 1 case, 짧은 iteration으로 실행한다.
   - 예: `HSTRICTV3D_GSTEPSMIX_0071` 또는 top-effect Heat case 1개.
   - `--evolution-num 2`, `--max-retries 0`, `--timeout 240` 정도로 smoke 우선.
6. 성공 여부는 `summary.json`, `rows.json`, per-problem result JSON, raw response parse status로 판단한다.

수용 기준:

- 최소 Heat 1 case에서 LLM 호출 → response 저장 → parse/validation → optimizer/evaluator → summary write까지 완료된다.
- 실패 시에도 실패 지점이 `credential_blocked`, `parse_error`, `validation_error`, `optimizer_error`, `report_write_error` 중 어디인지 명확히 공유된다.

### 5단계 — 가능하면 Wave Equation 동일 실험

1. Wave corpus 위치는 `data/benchmarks/strict_v3_diverse_300x2/wave`이다.
2. Heat runner가 `create_strict_v3_describe`에서 `u_tt`/wave equation도 처리하도록 되어 있으므로, Wave problem id를 넣어 동작하는지 먼저 smoke한다.
3. 단, 현재 파일명은 `heat_llm_top_effect_runner.py`라 의미상 Heat 중심이다. Wave까지 확장하려면 다음 중 하나를 선택한다.
   - 빠른 확인: 기존 runner에 Wave problem id를 직접 넣고 출력 경로만 `results/.../wave_smoke`로 둔다.
   - 정리 후 확장: 공통 runner 이름으로 별도 wrapper를 만들고 Heat/Wave 모두 같은 CLI로 실행한다.
4. Wave도 leaky diagnostic prompt를 허용할 수 있으나, Heat와 동일하게 upper-bound diagnostic으로만 표시한다.

수용 기준:

- 가능하면 Wave 1 case smoke가 Heat와 같은 수준으로 완료된다.
- 실패하면 Heat와 달리 어떤 계약/데이터/프롬프트 조건에서 막혔는지 보고한다.

## 예상 산출물

- `docs/experiments/03_strict_v3_diverse_3000_template_benchmark/012_heat_ic_robin_and_derivative_audit.md`
  - Heat 초기조건 Robin 만족 여부
  - 초기조건 랜덤 세팅 요약
  - LLM/weak-form 수치 근사 방식 정리
- `results/experiments/strict_v3_diverse_3000_template_benchmark/012_llm_execution_smoke/heat/...`
  - Heat leaky/no-leak smoke 실행 결과
- `results/experiments/strict_v3_diverse_3000_template_benchmark/012_llm_execution_smoke/wave/...`
  - 가능 시 Wave smoke 실행 결과
- 최종 공유 요약
  - Heat IC Robin residual 표
  - derivative approximation 표
  - LLM smoke status table
  - Wave 실행 여부 및 결과/실패 사유

## 리스크 및 대응

| 리스크 | 대응 |
| --- | --- |
| API key가 없거나 막힘 | 결과를 `credential_blocked`로 명확히 기록하고 dry-run/prompt-loop smoke까지만 완료 |
| leaky prompt 결과를 실제 성능으로 오해 | 모든 leaky 산출물에 diagnostic-only 라벨과 공정성 제외 문구 추가 |
| Heat runner 이름/기본 출력 경로가 혼동 유발 | 실행 시 `--output-dir results/...`를 명시하고 결과/문서/계획을 분리 |
| Wave problem id 경로 처리 실패 | `adapter.paths_for_problem`/metadata family 판별부터 별도 smoke로 확인 |
| 수치미분 경로 혼동 | solver-trace 경로와 weak-form 보조 경로를 표에서 분리 |

## 우선순위

1. Heat IC Robin residual + random setting 확인.
2. derivative approximation 정리.
3. Heat LLM execution smoke 성공 여부 확인.
4. Wave LLM execution smoke 시도.
5. 결과 공유 문서 작성.
