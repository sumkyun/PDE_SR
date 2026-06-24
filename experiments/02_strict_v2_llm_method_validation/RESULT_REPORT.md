# strict_v2 LLM method-validation report

- 작성일: 2026-06-08
- 정리 갱신: 2026-06-09
- 실험 폴더: `/home/sum/Document/PDESR/experiments/02_strict_v2_llm_method_validation/`
- top-level 바로가기: `/home/sum/Document/PDESR/experiments/02_strict_v2_llm_method_validation/RESULT_REPORT.md`
- 데이터 root: `/home/sum/Document/PDESR/data/benchmarks/strict_v2`
- 모델 제한: `google/gemini-2.5-flash-lite` only

## 0. 결론부터

**벤치마크 데이터 자체는 heat 100개 + wave 100개 = 총 200개가 맞다.** 여기서 8개라고 부르는 것은 데이터셋 크기가 아니라, 그 200개 중 clean/non-leaky Gemini LLM 실험을 먼저 돌린 pilot subset 크기다. 전체 200문제에 대해 돌린 LLM run도 있기는 하지만, 그 run은 `shape_v2` prompt가 benchmark generator prior를 포함했으므로 clean blind discovery 성능으로 쓰면 안 된다.

200개 benchmark 중 clean 8문제 pilot subset에서:

| method | rows | mean shape corr | median shape corr | corr>=0.85 | corr>=0.70 | mean f_nmse | median f_nmse | f_nmse<=0.20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iterative SR clean base | 8 | 0.8477 | 0.9090 | 6 | 6 | 0.2473 | 0.1772 | 4 |
| weak_top5 deterministic | 8 | 0.4212 | 0.4433 | 0 | 1 | 0.7672 | 0.8430 | 0 |
| weak_full dictionary | 8 | 0.4457 | 0.3858 | 1 | 1 | 5.5484 | 3.9540 | 0 |
| zero_f | 8 | undefined | undefined | 0 | 0 | 1.0000 | 1.0000 | 0 |

해석:

- clean iterative SR는 8개 중 6개는 forcing shape를 꽤 잘 맞췄다.
- 실패한 2개는 wave localized oscillation 문제다.
- weak-form/zero baseline은 원함수 `f(x)` 개형 복원 기준에서는 약했다.
- 따라서 현재 clean 결론은 “가능성은 있지만 localized forcing에는 취약하다”이다. “전체 200개에서 LLM이 잘 찾았다”는 결론은 아직 없다.

## 1. 데이터셋과 실험 범위 구분

데이터셋:

- `data/benchmarks/strict_v2/heat`: accepted 100개
- `data/benchmarks/strict_v2/wave`: accepted 100개
- 총 accepted benchmark: 200개

실험 범위:

- clean/non-leaky Gemini LLM run: 8문제 pilot subset만 완료
- all-200 LLM run: 완료됐지만 `shape_v2` leaky/oracle-guided ablation이라 clean 성능으로 계산하면 안 됨
- all-200 non-LLM baselines: zero/weak baselines 비교는 존재

100개씩 전체 결과는 별도 문서에 정리했다:

```text
experiments/02_strict_v2_llm_method_validation/ALL_200_RESULTS.md
```

핵심만 쓰면 `shape_v2` all-200 run 기준으로 전체 mean f NMSE는 `0.2901`이지만, exact formula match는 `0/200`, exact symbol-set match는 `1/200`, mean symbol Jaccard는 `0.2469`다. 즉 값 fitting은 됐지만 원래 forcing term의 수식 심볼 구조는 거의 못 맞췄다. 단, 이 run은 generator prior가 들어간 ablation이라 clean 성능은 아니다.

심볼 복원 가설 sweep은 아래 문서에 따로 정리했다:

```text
experiments/02_strict_v2_llm_method_validation/SYMBOLIC_RECOVERY_HYPOTHESIS_RESULTS.md
```

핵심은 `f NMSE`를 거의 0으로 낮추는 큰 dictionary OMP도 exact symbol-set은 `0/200`이었다는 점이다. 반대로 clean `blind_family_mdl_lam0.75`는 mean f NMSE `0.0371`, exact symbol-set `44/200`, mean symbol Jaccard `0.3500`으로 심볼 기준에서는 가장 유의미했다. 따라서 다음 방향은 bigger dictionary가 아니라 symbolic complexity penalty / MDL / pruning이다.

## 2. clean 실험 구성

Run:

```text
outputs/pilot_strict_v2_llm_eight_20260608T055558Z/
```

대상 8문제:

```text
HBENCH_STRICT_V2_002
HBENCH_STRICT_V2_025
HBENCH_STRICT_V2_026
HBENCH_STRICT_V2_168
WBENCH_STRICT_V2_001
WBENCH_STRICT_V2_027
WBENCH_STRICT_V2_032
WBENCH_STRICT_V2_100
```

설정:

- model: `google/gemini-2.5-flash-lite`
- root: `data/benchmarks/strict_v2`
- iterative SR: base prompt, 3 evolution, 3 equations, 12 max params
- weak-form: same 8 problems, top-k term-selection baseline
- success accounting: fallback/parse/credential/validation/runtime failures are not LLM success

LLM call accounting:

| method | rows | llm_success | fallback | parse_error | credential_blocked | validation_error | runtime_error |
|---|---:|---:|---:|---:|---:|---:|---:|
| weak_form | 8 | 8 | 0 | 0 | 0 | 0 | 0 |
| iterative_sr | 8 | 8 | 0 | 0 | 0 | 0 | 0 |

## 3. f 원함수 개형 기준 결과

기준 metric:

- `shape_corr`: dense grid에서 true `f(x)`와 recovered `f_hat(x)`의 centered Pearson correlation
- `f_nmse`: dense grid에서 원함수 값 자체의 NMSE
- `sign_agreement`: 부호 일치율
- trajectory/forward NMSE만으로는 forcing 위치·폭·부호 오류를 숨길 수 있어서 보조지표로만 봐야 한다.

Clean iterative SR 결과 요약:

- mean shape corr: `0.8477`
- median shape corr: `0.9090`
- corr >= 0.85: `6/8`
- corr >= 0.70: `6/8`
- mean f_nmse: `0.2473`
- median f_nmse: `0.1772`
- f_nmse <= 0.20: `4/8`

잘 맞은 쪽은 heat 다수와 일부 wave이고, 못 맞은 쪽은 `WBENCH_STRICT_V2_027`, `WBENCH_STRICT_V2_100`처럼 localized oscillation이 강한 wave forcing이다. 자세한 실패 특성은 `FORCING_FAILURE_CHARACTERISTICS.md`에 정리했다.

## 4. failure 특성 요약

Clean base prompt가 못 찾은 forcing term의 공통 패턴:

1. `Gaussian envelope * sin/cos(k*pi*x)` 같은 국소 진동 곱 구조
2. center가 `x≈0.16~0.20`처럼 왼쪽 boundary 근처
3. width와 carrier frequency를 동시에 맞춰야 하는 구조
4. pure Fourier나 pure Gaussian bump로는 위치/폭/부호가 틀어짐
5. forward trajectory가 어느 정도 맞아도 `f(x)` 원함수는 틀릴 수 있음

한 줄 요약: clean base prompt는 **왼쪽 boundary 근처에 국소화된 Gaussian envelope와 고주파 sin/cos carrier가 곱해진 localized oscillation**에 약했다.

## 5. `shape_v2`는 왜 clean 결과가 아닌가

`shape_v2`는 사용자 지적대로 clean benchmark 성능으로 보면 안 된다. 문제별 정답 계수나 정확한 식을 직접 주지는 않았지만, prompt에 strict_v2 생성기가 쓰는 localized family와 center prior 예시가 들어갔다.

따라서 `shape_v2` 수치는 다음 의미로만 유효하다.

- 유효: “LLM+optimizer가 generator family prior를 알 때 solver-trace 데이터에서 f 개형을 얼마나 fit할 수 있는가?”
- 무효: “LLM이 정답 family를 모르는 상태에서 f를 발견했다.”

## 6. leaky/oracle-guided ablation 결과

아래 결과는 clean 성능이 아니라 upper-bound 성격의 ablation이다.

### all-200 `shape_v2` screening

Run:

```text
outputs/strict_v2_shape_v2_all_screen3_20260608T064356Z/
outputs/strict_v2_compare_all_shape_v2_screen3_fixed_20260608T073835Z/comparison/
```

| method | rows | mean shape corr | median shape corr | corr>=0.85 | corr>=0.70 | mean f_nmse | median f_nmse | f_nmse<=0.20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_v2_all_screen3 | 200 | 0.8049 | 0.8689 | 113 | 153 | 0.2901 | 0.2286 | 88 |
| weak_top5 deterministic | 200 | 0.5667 | 0.6137 | 28 | 76 | 0.6528 | 0.6872 | 13 |
| weak_full dictionary | 200 | 0.4432 | 0.4005 | 9 | 25 | 6.3290 | 4.3885 | 7 |
| zero_f | 200 | undefined | undefined | 0 | 0 | 1.0000 | 1.0000 | 0 |

해석은 “generator prior를 주면 optimizer가 weak baselines보다 훨씬 잘 fit한다”이지, “blind LLM discovery가 성공했다”가 아니다.

### 8문제 `shape_v2` high-budget

Run:

```text
outputs/strict_v2_shape_v2_eight_20260608T063824Z/
outputs/strict_v2_compare_eight_shape_v2_20260608T064234Z/comparison/
```

| method | rows | mean shape corr | corr>=0.85 | mean f_nmse | f_nmse<=0.20 |
|---|---:|---:|---:|---:|---:|
| shape_v2_eight | 8 | 0.9613 | 8 | 0.0705 | 8 |
| base_iter8 clean | 8 | 0.8477 | 6 | 0.2473 | 4 |

이 차이는 prompt prior의 효과를 보여주는 ablation으로만 둔다.

## 7. 다음에 해야 할 clean 실험

1. all-200 clean LLM run을 따로 실행한다.
   - prompt에서 strict_v2 generator family, center list, localized prior 예시를 제거한다.
   - generic grammar만 허용한다.
2. localized-product search를 prompt가 아니라 알고리즘 후보 생성 쪽으로 넣는다.
   - 예: `Gaussian(c,w) * sin(kπx)`, `Gaussian(c,w) * cos(kπx)`를 넓은 grid/random search로 생성.
   - 특정 benchmark center 목록은 쓰지 않는다.
3. metric은 계속 `f(x)` 원함수 기준으로 본다.
   - `shape_corr`, `f_nmse`, sign agreement, argmax/argmin 위치 error.
4. clean all-200이 끝나기 전까지는 `shape_v2` 수치를 주 논문/보고서 성능으로 쓰지 않는다.

## 8. 재현 명령

Clean 8문제 pilot은 이미 실행되어 있다. 기존 clean comparison 재생성:

```bash
/home/sum/miniconda3/bin/conda run -n pdesr python experiments/02_strict_v2_llm_method_validation/compare_methods.py \
  --run-id strict_v2_compare_eight_clean_YYYYMMDDTHHMMSSZ \
  --problem-scope eight \
  --baselines zero weak_topk weak_full \
  --iterative-run base_iter8=experiments/02_strict_v2_llm_method_validation/outputs/pilot_strict_v2_llm_eight_20260608T055558Z
```

Leaky all-200 ablation 재현, 단 clean 성능으로 표기 금지:

```bash
/home/sum/miniconda3/bin/conda run -n pdesr python experiments/02_strict_v2_llm_method_validation/iterative_sr_pilot.py \
  --run-id strict_v2_shape_v2_all_screen3_YYYYMMDDTHHMMSSZ \
  --root data/benchmarks/strict_v2 \
  --model google/gemini-2.5-flash-lite \
  --phase all \
  --prompt-variant shape_v2 \
  --evolution-num 3 \
  --num-equations 5 \
  --max-params 20 \
  --max-retries 1 \
  --timeout 300
```

## 9. 검증 상태

완료된 검증:

- strict_v2 adapter는 legacy `data/json`, `data/2D`, `data/sr`를 사용하지 않는다.
- strict_v2 clean pilot output은 no-overwrite output dir에 격리되어 있다.
- comparison runner는 scalar recovered function을 dense grid로 broadcast해 평가한다.
- hard/eight/all scope filtering은 iterative rows에도 적용된다.
- `shape_v2` 결과는 보고서와 README에서 leaky/oracle-guided ablation으로 재분류했다.

남은 gap:

- all-200 clean LLM run은 아직 없다.
- current all-200 LLM number는 `shape_v2`라서 clean benchmark score가 아니다.
