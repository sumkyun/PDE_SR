> **핵심 질문:** 가능하다면 Wave 방정식에 대해서도 동일한 LLM 실험을 진행하기

# Q4. Wave 방정식 동일 LLM 실험 진행 여부와 결과

작성일: 2026-06-18  
대상 case: `WSTRICTV3D_GSTEPSMIX_0265`

## 짧은 결론

**Wave도 동일한 RHS sidecar 기반 LLM 실험을 진행했다.**  
오류 없이 끝난 strict success run도 있다.

다만 run은 두 종류로 나눠 봐야 한다.

| run | 상태 | 해석 |
|---|---|---|
| feedback on | `hypothesis_error` | 성능은 좋았지만 feedback record 처리 실패 |
| feedback off | `llm_success` | 실행 성공 여부를 증명하는 strict success run |

따라서 “Wave도 동일 실험을 했는가?”에 대한 답은 **예**다.

## Wave case 정보

| 항목 | 값 |
|---|---:|
| problem | `WSTRICTV3D_GSTEPSMIX_0265` |
| equation | Wave |
| true Robin scalar `g` | `-7.476e-1` |
| initial velocity | `0.0` |
| metadata | `data/benchmarks/strict_v3_diverse_300x2/wave/json/WSTRICTV3D_GSTEPSMIX_0265.json` |

방정식:

$$
u_{tt} = 0.02u_{xx} - 0.03u + 0.04f(x)
$$

## RHS sidecar 검증

Wave는 Heat의 `ut_rhs`가 아니라 `utt_rhs`를 사용한다.

$$
f(x) = \frac{u_{tt}^{rhs} - \alpha u_{xx}^{rhs} - \beta u^{rhs}}{\gamma}
$$

| 항목 | 값 |
|---|---:|
| derivative key | `utt_rhs` |
| RHS call records | `1e4` |
| train rows | `99` |
| test OOD rows | `99` |
| identity error | `0.0` |
| recovered `f` max error | `4.4e-15` |
| recovered `f` mean abs error | `3.9e-16` |
| mean Robin `g` | `-7.476e-1` |

즉 Wave도 사후 finite difference가 아니라 solver RHS-call trace의 `u_tt`, `u_xx`, `u`를 사용했다.

## Run 1: feedback on

| 항목 | 값 |
|---|---:|
| run id | `one_wave_sidecar_step_prompt_50iter_20260617T121618Z` |
| hypothesis feedback | `three_way_plus_residual` |
| evolution num | `50` |
| final status | `hypothesis_error` |
| raw responses | `60` |
| raw parse failures | `10` |
| raw validation failures | `16` |
| leakage marker | `0` |
| pollution marker | `0` |

성능은 이 run이 더 좋았다.

| 지표 | 값 |
|---|---:|
| best `x0_t` MSE | `2.5e-3` |
| best `x1_t` MSE | `4.1e-19` |
| OOD NMSE | `7.1e-6` |
| final-time NMSE | `8.1e-6` |
| grid `f_hat` vs true `f` MSE | `2.5e-3` |
| grid max abs error | `1.3e-1` |

## Run 2: feedback off, strict success

| 항목 | 값 |
|---|---:|
| run id | `one_wave_sidecar_step_prompt_50iter_nohyp_20260617T123532Z` |
| hypothesis feedback | `none` |
| evolution num | `50` |
| final status | `llm_success` |
| `llm_success_count` | `1` |
| `runtime_error_count` | `0` |
| `hypothesis_error_count` | `0` |
| raw responses | `54` |
| raw parse failures | `4` |
| raw validation failures | `2` |
| leakage marker | `0` |
| pollution marker | `0` |

성능은 feedback-on run보다 낮지만, “오류 없이 실행 성공”은 이 run으로 확인된다.

| 지표 | 값 |
|---|---:|
| best `x0_t` MSE | `9.2e-1` |
| best `x1_t` MSE | `4.1e-19` |
| OOD NMSE | `2.3e-3` |
| final-time NMSE | `2.5e-3` |
| grid `f_hat` vs true `f` MSE | `1.0` |
| grid max abs error | `3.3` |

## 결과 위치

- strict success report: `results/strict_v3_rhs_sidecar_llm/one_wave_sidecar_step_prompt_50iter_nohyp_20260617T123532Z/RESULT_REPORT.md`
- strict success summary: `results/strict_v3_rhs_sidecar_llm/one_wave_sidecar_step_prompt_50iter_nohyp_20260617T123532Z/iterative_sr/summary.json`
- strict success row: `results/strict_v3_rhs_sidecar_llm/one_wave_sidecar_step_prompt_50iter_nohyp_20260617T123532Z/iterative_sr/results/WSTRICTV3D_GSTEPSMIX_0265.json`
- sidecar diagnostics: `results/strict_v3_rhs_sidecar_llm/one_wave_sidecar_step_prompt_50iter_nohyp_20260617T123532Z/sidecar_diagnostics/WSTRICTV3D_GSTEPSMIX_0265.json`
- feedback-on row: `results/strict_v3_rhs_sidecar_llm/one_wave_sidecar_step_prompt_50iter_20260617T121618Z/iterative_sr/results/WSTRICTV3D_GSTEPSMIX_0265.json`
