> **핵심 질문:** 정보 누설이 있는 프롬프트를 사용해서라도 LLM 실험 코드가 오류 없이 실행되는 것을 우선 확인하고, 그 결과를 공유하기

# Q3. Heat LLM 실험 코드 실행 확인 결과

작성일: 2026-06-18  
대상 case: `HSTRICTV3D_GSTEPSMIX_0071`

## 짧은 결론

**실행 확인 관점에서는 성공이다.**  
실제 LLM API 응답을 받아 50회 evolution 설정의 Heat run을 끝까지 돌렸고, 최종 row status는 `llm_success`였다.

핵심 질문은 “정답 `f`를 얼마나 예쁘게 복원했는가?”가 아니라 “정보 누설 prompt까지 써서라도 LLM 실험 코드가 오류 없이 도는가?”이다. 이 기준에서는 더 강한 결과가 나왔다. **정보 누설 prompt를 쓰지 않고도** no-leak `observable_v1` prompt로 성공했다.

## 실행한 run

| 항목 | 값 |
|---|---:|
| run id | `one_heat_sidecar_step_prompt_50iter_20260617T120036Z` |
| model | `google/gemini-2.5-flash-lite` |
| equation | Heat |
| case | `HSTRICTV3D_GSTEPSMIX_0071` |
| derivative source | `rhs_sidecar` |
| prompt variant | `observable_v1` |
| hypothesis feedback | `three_way_plus_residual` |
| evolution num | `50` |
| final status | `llm_success` |

## 무엇을 확인했나

이번 Q3에서 확인한 실행 경로는 다음이다.

1. OpenRouter/LLM API 호출이 실제로 되는가?
2. LLM raw response를 받아 JSON parse/retry loop가 작동하는가?
3. LLM 후보식을 validator가 검사하고, 유효 후보를 evaluator에 넘기는가?
4. RHS sidecar 기반 target으로 optimizer/evaluator가 끝까지 도는가?
5. hypothesis feedback까지 포함한 graph loop가 fatal error 없이 종료되는가?
6. 최종 report와 summary/result JSON이 저장되는가?

위 항목은 모두 통과했다.

## 실행 오류 여부

`summary.json` 기준 최종 row error는 없었다.

| 항목 | 값 |
|---|---:|
| `llm_success_count` | `1` |
| `parse_error_count` | `0` |
| `credential_blocked_count` | `0` |
| `validation_error_count` | `0` |
| `runtime_error_count` | `0` |
| `hypothesis_error_count` | `0` |

개별 raw response 중에는 깨진 JSON이나 후보 수 부족 같은 실패가 있었다. 하지만 이 실패들은 retry/validation loop 안에서 처리됐고, 최종 row 실패로 이어지지 않았다.

| 항목 | 값 |
|---|---:|
| `raw_response_count` | `66` |
| `raw_parse_failure_count` | `17` |
| `raw_validation_failure_count` | `24` |
| 저장된 successful iteration JSON | `49` |
| 최종 evolution 설정 | `50` |

따라서 “개별 LLM 응답이 항상 완벽했다”는 뜻은 아니다. 의미 있는 결론은 **개별 응답 실패가 있어도 실험 코드가 복구하며 최종 성공 상태까지 갔다**는 것이다.

## prompt leakage 확인

정보 누설 prompt는 사용하지 않았다. 성공 run은 no-leak `observable_v1` prompt였다.

| 항목 | 값 |
|---|---:|
| checked prompts | `115` |
| leakage marker | `0` |
| pollution marker | `0` |

따라서 원래 목표였던 “정보 누설 prompt라도 써서 실행 확인”보다 더 좋은 상태다. 정보 누설 없이 실행 성공을 확인했다.

## RHS sidecar sanity check

이 run은 저장 trajectory를 사후 finite difference 하는 경로가 아니라 RHS sidecar 경로를 썼다. Heat forcing target sanity check는 다음 식으로 했다.

$$
f(x)=\frac{u_t^{rhs}-\alpha u_{xx}^{rhs}-\beta u^{rhs}}{\gamma}
$$

| 항목 | 값 |
|---|---:|
| derivative key | `ut_rhs` |
| RHS call records | `1e4` |
| train rows | `99` |
| test OOD rows | `99` |
| identity error | `0.00` |
| recovered `f` max error | `1.08e-14` |
| recovered `f` mean abs error | `5.09e-16` |
| fitted/mean Robin `g` | `1.19` |

이 표의 목적은 성능 자랑이 아니라, evaluator에 들어간 RHS sidecar target이 PDE identity와 맞는지 확인하는 것이다.

## 부가 결과 성능

실행 성공 후 산출된 best 후보의 주요 수치는 다음이다. 이 항목은 Q3의 핵심이 아니라, 실행이 끝까지 갔기 때문에 나온 부가 산출물이다.

| 지표 | 값 |
|---|---:|
| best `x0_t` MSE | `6.49e-4` |
| best `x1_t` MSE | `4.05e-19` |
| best `x0_t` iteration | `49` |
| OOD NMSE | `5.42e-5` |
| final-time NMSE | `2.43e-5` |
| grid `f_hat` vs JSON `f` MSE | `6.36e-4` |
| grid max abs error | `0.11` |

이 결과는 한 개 Heat case의 smoke/sanity 성공 결과다. 전체 benchmark 일반화 성능 주장은 아니다.

## 결론

Q3의 답은 다음이다.

**LLM 실험 코드는 실제 API 응답, retry/validation, RHS sidecar evaluator, hypothesis feedback, report 저장까지 오류 없이 완료됐다.** 정보 누설 prompt는 필요 없었고, no-leak prompt로도 최종 `llm_success`를 얻었다.

## 결과 위치

- `results/strict_v3_rhs_sidecar_llm/one_heat_sidecar_step_prompt_50iter_20260617T120036Z/RESULT_REPORT.md`
- `results/strict_v3_rhs_sidecar_llm/one_heat_sidecar_step_prompt_50iter_20260617T120036Z/iterative_sr/summary.json`
- `results/strict_v3_rhs_sidecar_llm/one_heat_sidecar_step_prompt_50iter_20260617T120036Z/iterative_sr/results/HSTRICTV3D_GSTEPSMIX_0071.json`
- `results/strict_v3_rhs_sidecar_llm/one_heat_sidecar_step_prompt_50iter_20260617T120036Z/sidecar_diagnostics/HSTRICTV3D_GSTEPSMIX_0071.json`
