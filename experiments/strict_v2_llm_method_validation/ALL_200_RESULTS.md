# strict_v2 100개씩 전체 결과 정리

- 데이터셋: `data/benchmarks/strict_v2`
- heat: 100개
- wave: 100개
- 총 benchmark: 200개
- 전체 run: `outputs/strict_v2_shape_v2_all_screen3_20260608T064356Z/`
- comparison: `outputs/strict_v2_compare_all_shape_v2_screen3_fixed_20260608T073835Z/comparison/`
- 모델: `google/gemini-2.5-flash-lite`
- run 설정: phase=`all`, prompt_variant=`shape_v2`, evolution=3, num_equations=5, max_params=20

주의: 이 200개 LLM run은 `shape_v2`라서 prompt에 generator prior가 들어간 leaky/oracle-guided ablation이다. 즉 “100개씩 전체를 돌린 결과”는 맞지만, clean blind discovery 성능으로 주장하면 안 된다.

## 1. 실행 성공 여부

| family | problems | LLM success | fallback | parse error | credential blocked | validation error | runtime error |
|---|---:|---:|---:|---:|---:|---:|---:|
| heat | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| wave | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| total | 200 | 200 | 0 | 0 | 0 | 0 | 0 |

## 2. heat 100개 결과

| method | n | mean corr | median corr | corr>=0.85 | corr>=0.70 | mean f_nmse | median f_nmse | f_nmse<=0.20 | mean sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_v2_all_screen3 | 100 | 0.8072 | 0.8697 | 58 | 79 | 0.2445 | 0.2017 | 50 | 0.8342 |
| weak_top5_deterministic | 100 | 0.5297 | 0.5823 | 11 | 32 | 0.7037 | 0.7522 | 4 | 0.6468 |
| weak_full_dictionary | 100 | 0.3875 | 0.3322 | 3 | 10 | 7.4785 | 5.9469 | 4 | 0.6586 |
| zero_f | 100 | undefined | undefined | 0 | 0 | 1.0000 | 1.0000 | 0 | 0.0002 |

요약:

- heat 100개에서 `shape_v2` 평균 shape corr는 `0.8072`.
- corr>=0.85 기준으로는 `58/100`.
- corr>=0.70 기준으로는 `79/100`.
- mean f_nmse는 `0.2445`.
- weak_top5보다 평균 corr는 높고, f_nmse는 낮다.

## 3. wave 100개 결과

| method | n | mean corr | median corr | corr>=0.85 | corr>=0.70 | mean f_nmse | median f_nmse | f_nmse<=0.20 | mean sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_v2_all_screen3 | 100 | 0.8027 | 0.8658 | 55 | 74 | 0.3357 | 0.2633 | 38 | 0.7964 |
| weak_top5_deterministic | 100 | 0.6038 | 0.6728 | 17 | 44 | 0.6018 | 0.6082 | 9 | 0.7150 |
| weak_full_dictionary | 100 | 0.4989 | 0.4816 | 6 | 15 | 5.1795 | 3.2211 | 3 | 0.6827 |
| zero_f | 100 | undefined | undefined | 0 | 0 | 1.0000 | 1.0000 | 0 | 0.0004 |

요약:

- wave 100개에서 `shape_v2` 평균 shape corr는 `0.8027`.
- corr>=0.85 기준으로는 `55/100`.
- corr>=0.70 기준으로는 `74/100`.
- mean f_nmse는 `0.3357`.
- heat보다 wave가 f_nmse 기준으로 조금 더 어렵다.

## 4. 전체 200개 결과

| method | n | mean corr | median corr | corr>=0.85 | corr>=0.70 | mean f_nmse | median f_nmse | f_nmse<=0.20 | mean sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_v2_all_screen3 | 200 | 0.8049 | 0.8689 | 113 | 153 | 0.2901 | 0.2286 | 88 | 0.8153 |
| weak_top5_deterministic | 200 | 0.5667 | 0.6137 | 28 | 76 | 0.6528 | 0.6872 | 13 | 0.6809 |
| weak_full_dictionary | 200 | 0.4432 | 0.4005 | 9 | 25 | 6.3290 | 4.3885 | 7 | 0.6707 |
| zero_f | 200 | undefined | undefined | 0 | 0 | 1.0000 | 1.0000 | 0 | 0.0003 |

전체 요약:

- `shape_v2` all-200은 200/200 LLM call이 성공했다.
- 평균 shape corr는 `0.8049`.
- corr>=0.85는 `113/200`.
- corr>=0.70은 `153/200`.
- mean f_nmse는 `0.2901`.
- baseline 대비 forcing shape fit은 좋아졌지만, generator prior가 들어간 결과라 clean 성능은 아니다.

## 5. 잘 안 맞은 케이스

### heat worst by shape corr

| problem | shape corr | f_nmse | sign agreement |
|---|---:|---:|---:|
| HBENCH_STRICT_V2_119 | 0.000 | 0.490 | 0.749 |
| HBENCH_STRICT_V2_473 | 0.109 | 0.418 | 0.800 |
| HBENCH_STRICT_V2_088 | 0.314 | 0.018 | 1.000 |
| HBENCH_STRICT_V2_347 | 0.368 | 0.277 | 0.922 |
| HBENCH_STRICT_V2_178 | 0.446 | 0.729 | 0.499 |

### wave worst by shape corr

| problem | shape corr | f_nmse | sign agreement |
|---|---:|---:|---:|
| WBENCH_STRICT_V2_341 | 0.230 | 0.960 | 0.469 |
| WBENCH_STRICT_V2_044 | 0.313 | 0.901 | 0.503 |
| WBENCH_STRICT_V2_905 | 0.373 | 0.861 | 0.657 |
| WBENCH_STRICT_V2_671 | 0.386 | 0.872 | 0.333 |
| WBENCH_STRICT_V2_1677 | 0.391 | 0.842 | 0.579 |

## 6. 잘 맞은 케이스

### heat best by shape corr

| problem | shape corr | f_nmse | sign agreement |
|---|---:|---:|---:|
| HBENCH_STRICT_V2_394 | 0.992 | 0.023 | 0.878 |
| HBENCH_STRICT_V2_033 | 0.991 | 0.008 | 0.992 |
| HBENCH_STRICT_V2_154 | 0.988 | 0.024 | 0.998 |
| HBENCH_STRICT_V2_130 | 0.987 | 0.025 | 0.964 |
| HBENCH_STRICT_V2_479 | 0.986 | 0.032 | 0.926 |

### wave best by shape corr

| problem | shape corr | f_nmse | sign agreement |
|---|---:|---:|---:|
| WBENCH_STRICT_V2_1877 | 1.000 | 0.000 | 0.996 |
| WBENCH_STRICT_V2_2011 | 1.000 | 0.000 | 0.998 |
| WBENCH_STRICT_V2_394 | 0.999 | 0.002 | 0.984 |
| WBENCH_STRICT_V2_1104 | 0.991 | 0.017 | 0.956 |
| WBENCH_STRICT_V2_1732 | 0.988 | 0.039 | 0.990 |

## 7. 한 줄 결론

100개씩 전체를 돌린 `shape_v2` run 기준으로는 heat/wave 모두 평균 shape corr가 약 `0.80`이고, 전체 `113/200`이 corr>=0.85다. 그러나 이건 generator prior가 들어간 ablation 결과라서, clean all-200 성능은 별도로 다시 돌려야 한다.
