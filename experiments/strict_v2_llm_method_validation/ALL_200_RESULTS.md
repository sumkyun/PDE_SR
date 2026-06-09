# strict_v2 전체 200개 결과: f NMSE와 수식 심볼 일치

- 데이터: heat 100개 + wave 100개 = 총 200개
- run: `outputs/strict_v2_shape_v2_all_screen3_20260608T064356Z/`
- comparison: `outputs/strict_v2_compare_all_shape_v2_screen3_fixed_20260608T073835Z/comparison/`
- 모델: `google/gemini-2.5-flash-lite`
- 주의: `shape_v2`는 generator prior가 들어간 ablation이므로 clean blind 성능은 아님.

## 지표 정의

- `f NMSE`: true `f(x)`와 recovered `f_hat(x)` 값의 normalized MSE.
- `exact formula match`: recovered 수식 문자열이 true `f` 수식과 사실상 같은 경우. 계수/항 순서/구조까지 맞아야 함.
- `symbol-set match`: 수식에서 추출한 coarse symbol set이 완전히 같은 경우.
- `symbol Jaccard`: true symbol set과 recovered symbol set의 교집합/합집합. 여기서는 `sin_k`, `cos_k`, `gaussian`, `tanh`, `rational`, `poly_k`, `localized_sin_k`, `localized_cos_k` 같은 coarse symbols 기준이다.

즉 아래 “심볼” 수치는 exact symbolic recovery가 아니라 coarse symbolic-overlap 진단이다.

## heat 100개

| method | mean f NMSE | median f NMSE | f NMSE <= 0.20 | exact formula match | exact symbol-set match | mean symbol Jaccard | median symbol Jaccard | Jaccard >= 0.50 | Jaccard >= 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_v2_all_screen3 | 0.2445 | 0.2017 | 50/100 | 0/100 | 1/100 | 0.2467 | 0.2000 | 12/100 | 1/100 |

## wave 100개

| method | mean f NMSE | median f NMSE | f NMSE <= 0.20 | exact formula match | exact symbol-set match | mean symbol Jaccard | median symbol Jaccard | Jaccard >= 0.50 | Jaccard >= 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_v2_all_screen3 | 0.3357 | 0.2633 | 38/100 | 0/100 | 0/100 | 0.2470 | 0.2361 | 3/100 | 0/100 |

## 전체 200개

| method | mean f NMSE | median f NMSE | f NMSE <= 0.20 | exact formula match | exact symbol-set match | mean symbol Jaccard | median symbol Jaccard | Jaccard >= 0.50 | Jaccard >= 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_v2_all_screen3 | 0.2901 | 0.2286 | 88/200 | 0/200 | 1/200 | 0.2469 | 0.2000 | 15/200 | 1/200 |

## 요약

- 값 기준 NMSE는 어느 정도 낮아졌다: 전체 mean f NMSE `0.2901`.
- 하지만 수식 심볼 기준으로는 거의 못 맞췄다.
  - exact formula match: `0/200`
  - exact symbol-set match: `1/200`
  - mean symbol Jaccard: `0.2469`
  - Jaccard >= 0.50: `15/200`
- 결론: `shape_v2`는 `f(x)` 값을 fitting하는 데는 효과가 있었지만, 원래 forcing term의 **수식 심볼 구조를 정확히 복원한 실험은 아니다**.
