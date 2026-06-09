# strict_v2 심볼 복원 가설 실행 결과

- 실행일: 2026-06-09
- 데이터: `strict_v2` heat 100개 + wave 100개 = 전체 200개
- 실행 스크립트: `symbolic_recovery_hypothesis_sweep.py`
- 실행 산출물: `outputs/strict_v2_symbolic_hypothesis_sweep_20260609/symbolic_hypothesis_sweep/`
- 44개 coarse match 계산식: `SYMBOLIC_RECOVERY_MATCHED_44_SIMPLIFIED.md`
- 선택 데이터: SR CSV의 `x0`, `x0_t` forcing 샘플과 held-out ID CSV만 사용
- 평가 데이터: hidden true formula는 **평가/진단에만** 사용
- 주의: `oracle_family_gate`는 generator `candidate_family`를 쓰므로 leaky upper-bound다.

## 결론

심볼까지 맞추려면 단순히 `f(x)` 값 NMSE를 더 낮추는 방향은 거의 의미가 없었다.

가장 유의미했던 방향은 다음 두 가지다.

1. **심볼/구조 복잡도 패널티가 있는 family-level MDL 선택**
   - clean variant 중 가장 좋은 심볼 결과: `blind_family_mdl_lam0.75`
   - exact symbol-set: `44/200`
   - mean symbol Jaccard: `0.3500`
   - mean f NMSE: `0.0371`
   - 기존 shape_v2 all-200의 exact symbol-set `1/200`, mean Jaccard `0.2469`보다 심볼 쪽은 개선됨.

2. **overcomplete fit 이후 contribution pruning**
   - `train_omp_expanded_max8_prune0.2`
   - exact symbol-set: `33/200`
   - mean symbol Jaccard: `0.2687`
   - mean f NMSE: `0.0354`
   - 큰 dictionary로 먼저 맞춘 뒤 작은 기여항을 자르면 심볼 잡음이 줄어듦.

반대로 탈락한 가설은 다음이다.

- **dictionary만 크게 늘리면 심볼도 맞을 것** → 틀림.
  - `train_omp_expanded_max8`은 mean f NMSE가 `0.000575`까지 내려갔지만 exact symbol-set은 `0/200`, mean symbol Jaccard는 `0.0905`로 더 나빴다.
  - 값은 거의 완벽히 맞추면서도 완전히 다른 proxy term 조합을 고르는 현상이 강했다.

## 전체 결과표

기존 기준:

| method | mean f NMSE | exact formula match | exact symbol-set | mean symbol Jaccard |
|---|---:|---:|---:|---:|
| shape_v2_all_screen3 | 0.2901 | 0/200 | 1/200 | 0.2469 |

이번 sweep:

| method | mean f NMSE | median f NMSE | f NMSE <= 0.20 | exact symbol-set | mean symbol Jaccard | Jaccard >= 0.50 | Jaccard >= 0.80 | mean terms | 해석 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `train_omp_legacy_max5` | 0.0123 | 0.00353 | 198/200 | 0/200 | 0.1349 | 4/200 | 0/200 | 5.00 | 값은 좋지만 심볼은 나쁨 |
| `train_omp_expanded_max8` | 0.000575 | 0.000115 | 200/200 | 0/200 | 0.0905 | 0/200 | 0/200 | 8.00 | 큰 dictionary 단독은 proxy overfit |
| `train_omp_expanded_max8_prune0.2` | 0.0354 | 0.0160 | 197/200 | 33/200 | 0.2687 | 52/200 | 33/200 | 1.98 | pruning은 유의미 |
| `blind_family_mdl_lam0.35` | 0.00716 | 0.000227 | 199/200 | 30/200 | 0.3068 | 45/200 | 34/200 | 5.90 | 약한 MDL, 값/심볼 균형 |
| `blind_family_mdl_lam0.75` | 0.0371 | 0.00147 | 190/200 | 44/200 | 0.3500 | 59/200 | 48/200 | 4.23 | clean variant 중 심볼 최선 |
| `oracle_family_gate` | 0.00239 | 0.000117 | 200/200 | 31/200 | 0.3558 | 57/200 | 38/200 | 8.07 | leaky upper-bound; family gate만으로는 부족 |

## 가설별 판정

### H1. 더 큰 generic dictionary가 심볼 복원을 해결한다

판정: **기각**.

근거:

- `train_omp_expanded_max8`은 2533개 term dictionary를 사용했다.
- mean f NMSE는 `0.000575`로 거의 완벽하다.
- 그런데 exact symbol-set은 `0/200`, mean symbol Jaccard는 `0.0905`다.

해석:

- overcomplete dictionary에서는 다른 basis 조합이 같은 `f(x)` 값을 매우 잘 근사한다.
- 값 목표만 최적화하면 원래 generator 심볼 대신 localized proxy, Fourier proxy, bump proxy가 쉽게 선택된다.
- 따라서 formula match가 안 되는 핵심 원인은 LLM 성능 부족만이 아니라 **값 기준 목적함수의 비식별성(non-identifiability)**이다.

### H2. sparse/pruning을 강하게 걸면 심볼 잡음이 줄어든다

판정: **부분 채택**.

근거:

- `train_omp_expanded_max8_prune0.2`
  - mean f NMSE: `0.0354`
  - exact symbol-set: `33/200`
  - mean symbol Jaccard: `0.2687`
- unpruned expanded OMP 대비:
  - exact symbol-set `0/200 -> 33/200`
  - mean Jaccard `0.0905 -> 0.2687`
  - mean terms `8.00 -> 1.98`

해석:

- OMP가 고르는 뒤쪽 residual correction term들이 심볼을 망친다.
- 작은 기여항 제거와 재평가가 필요하다.
- 다만 pruning만으로는 mixed family와 Fourier 세부항까지 충분히 복원하지 못한다.

### H3. family-level MDL / symbolic complexity penalty가 필요하다

판정: **채택**.

근거:

- `blind_family_mdl_lam0.75`
  - mean f NMSE: `0.0371`
  - exact symbol-set: `44/200`
  - mean symbol Jaccard: `0.3500`
  - Jaccard >= 0.80: `48/200`
- generator family와 선택 mode 일치: `88/200`

좋아진 family:

| candidate family | rows | mean f NMSE | exact symbol-set | mean symbol Jaccard |
|---|---:|---:|---:|---:|
| `localized_oscillation` | 28 | 0.0730 | 20/28 | 0.7381 |
| `polynomial` | 20 | ~0 | 10/20 | 0.8333 |
| `single_gaussian` | 11 | 0.00244 | 6/11 | 0.5455 |
| `fourier_low` | 26 | 0.000853 | 4/26 | 0.3799 |

해석:

- clean base에서 문제였던 localized oscillation은 MDL이 꽤 잘 잡는다.
- 원인은 localized term을 여러 개 겹쳐서 값을 맞추는 대신, 더 적은 핵심 product term을 선호하기 때문이다.
- 심볼 복원을 목표로 하면 objective는 `NMSE only`가 아니라 `NMSE + symbolic complexity`여야 한다.

### H4. family gate만 잘하면 해결된다

판정: **부분 채택, 단독으로는 부족**.

근거:

- `oracle_family_gate`는 true generator family를 사용한 leaky upper-bound다.
- mean f NMSE는 `0.00239`로 좋지만 exact symbol-set은 `31/200`에 그친다.
- family별로는 `single_gaussian`, `multi_gaussian`은 잘 맞지만, `mixed_bump_fourier`, `mixed_all`, `localized_oscillation`, Fourier 계열은 여전히 proxy term을 많이 고른다.

해석:

- family classifier는 필요하지만 충분하지 않다.
- 같은 family 안에서도 center/width/frequency/product structure를 과잉 term으로 대체할 수 있다.
- 따라서 family gate 뒤에도 MDL, pruning, nonlinear parameter refinement가 필요하다.

## 다음에 실제로 해볼 만한 것

우선순위는 다음이다.

1. **실험 objective를 바꾸기**
   - 현재: validation `f NMSE` 중심
   - 제안: `validation f NMSE + λ * symbolic_complexity + family_switch_penalty`
   - localized product term, Gaussian, rational, tanh는 구조 파라미터 수에 따라 더 큰 penalty를 줘야 한다.

2. **두 단계 family gate**
   - 먼저 `fourier / polynomial / gaussian / rational / localized / mixed`를 고른다.
   - 그 다음 해당 grammar 안에서만 OMP/LLM/SR을 돌린다.
   - 단, oracle 결과상 family gate만으로 부족하므로 support-level MDL도 같이 써야 한다.

3. **post-fit pruning + refit을 기본 루프에 넣기**
   - 후보를 많이 뽑은 뒤 contribution 또는 validation tolerance로 줄인다.
   - 남은 support만 다시 least-squares/refit한다.

4. **mixed family 전용 decomposition**
   - 이번 결과에서 `mixed_bump_fourier`, `mixed_all`, `mixed_fourier_poly`는 계속 약했다.
   - global Fourier/poly를 먼저 맞추고 residual에서 bump/localized term을 찾는 staged recovery가 필요하다.

5. **비선형 파라미터 refinement**
   - 현재 grid는 center/width를 fixed term으로 넣는다.
   - 심볼 후보가 잡힌 뒤 `c`, `w`, frequency/order를 nonlinear least-squares로 refine하고 canonicalize해야 formula match에 가까워진다.

## 한 줄 요약

심볼 복원에는 “더 잘 맞는 값”보다 “덜 복잡한 설명”이 더 중요했다. 큰 dictionary는 `f NMSE`를 거의 0으로 만들지만 심볼은 망쳤고, MDL/복잡도 패널티와 pruning을 넣었을 때만 symbol-set match가 의미 있게 올라갔다.
