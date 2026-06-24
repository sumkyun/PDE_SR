# strict_v2 forcing term 실패 특성 정리

- 작성일: 2026-06-08
- 분석 위치: `/home/sum/Document/PDESR/experiments/02_strict_v2_llm_method_validation/`
- benchmark root: `/home/sum/Document/PDESR/data/benchmarks/strict_v2`
- 기준: **clean / non-leaky 결과만 사용**
- 제외: `shape_v2` 결과는 generator family/center prior가 prompt에 들어간 leaky ablation이므로 여기서 실패/성공 판단에 쓰지 않는다.

## 1. 결론

현재 clean LLM 결과에서 못 찾은 forcing term의 핵심 특징은 다음이다.

1. **localized oscillation**이 제일 문제였다.  
   즉 `Gaussian envelope * sin/cos(k*pi*x)` 꼴처럼, 특정 위치에만 존재하는 진동 forcing이다.
2. 특히 **center가 도메인 가운데가 아니라 왼쪽 경계 근처(`x≈0.16~0.20`)**이고, **폭이 좁거나 중간 폭(`w≈0.13~0.25`)**인 경우가 어려웠다.
3. 실패한 예측식은 대개 true 구조인 `exp(-((x-c)/w)^2) * sin/cos(k*pi*x)`를 잡지 못하고,
   - 순수 global Fourier `sin(k*pi*x)`, `cos(k*pi*x)`만 쓰거나,
   - Gaussian bump는 쓰더라도 center를 `0.5` 근처로 잘못 두거나,
   - envelope와 carrier의 곱 구조를 분리해서 놓쳤다.
4. heat pilot에서는 개형 자체는 대체로 맞았고, 실패라기보다 **고주파/세부항 누락으로 f_nmse가 조금 높아진 borderline**이 있었다.
5. wave pilot의 localized oscillation 2개는 clean base prompt에서 진짜 실패였다. 둘 다 `shape_corr < 0.70`이고 `f_nmse > 0.50`이다.

즉 지금 기준에서 “잘 못찾은 f”는 단순히 계수가 큰/작은 문제가 아니라, **basis search가 위치·폭·곱 구조를 동시에 맞춰야 하는 국소 진동 forcing**이다.

## 2. 사용한 evidence

### clean LLM pilot

- run: `outputs/pilot_strict_v2_llm_eight_20260608T055558Z/`
- comparison: `outputs/strict_v2_compare_eight_shape_v2_20260608T064234Z/comparison/rows.json`
- 사용 method: `base_iter8`만 사용
- 제외 method: `shape_v2_eight`는 사용하지 않음

clean base 8문제 요약:

| metric | value |
|---|---:|
| rows | 8 |
| mean shape corr | 0.8477 |
| median shape corr | 0.9090 |
| corr >= 0.85 | 6 / 8 |
| corr >= 0.70 | 6 / 8 |
| mean f_nmse | 0.2473 |
| median f_nmse | 0.1772 |
| f_nmse <= 0.20 | 4 / 8 |

여기서 poor recovery 정의는 다음처럼 잡았다.

- **failure**: `shape_corr < 0.70` 또는 `f_nmse > 0.50`
- **borderline**: `shape_corr >= 0.70`이지만 `f_nmse > 0.20`

## 3. failure 사례

### 3.1 `WBENCH_STRICT_V2_100` — 가장 나쁜 clean 실패

| item | value |
|---|---|
| PDE | wave |
| candidate family | `localized_oscillation` |
| true f | `(8)*((3.2455899)*(2.4584904*exp(-((x - 0.20396088)/0.1299372)**2)*sin(5*pi*x)))` |
| clean recovered f | `(-3.09917*sin(2πx)) + (3.06778*sin(3πx)) + (10.7776*sin(4πx))` |
| shape corr | 0.4849 |
| f_nmse | 0.7675 |

특징:

- true f는 `x≈0.204`에 몰린 **좁은 Gaussian envelope**와 `sin(5πx)` carrier의 곱이다.
- recovered f는 Gaussian envelope가 전혀 없는 global sine 조합이다.
- 따라서 주파수 비슷한 global wave를 맞추려 했지만, true forcing의 “왼쪽에만 국소적으로 존재하는 구조”를 놓쳤다.
- 이 경우 계수 scaling만으로는 해결되지 않는다. 구조적으로 `localized envelope * high-frequency carrier` 후보가 필요하다.

### 3.2 `WBENCH_STRICT_V2_027` — 부분적으로 잡았지만 위치/곱 구조 실패

| item | value |
|---|---|
| PDE | wave |
| candidate family | `localized_oscillation` |
| true f | `(4)*((3.1910674)*(-2.3262828*exp(-((x - 0.16336586)/0.2521882)**2)*cos(3*pi*x)))` |
| clean recovered f | `(-15.522*cos(2πx)) + (10.573*x) + (-20.8602*exp(-50*(x - 0.5)^2))` |
| shape corr | 0.6501 |
| f_nmse | 0.5814 |

특징:

- true f는 `x≈0.163`에 중심을 둔 Gaussian envelope와 `cos(3πx)`의 곱이다.
- recovered f는 Gaussian bump를 쓰긴 했지만 center가 `0.5`로 잘못 들어갔고, `cos(3πx)` carrier와 envelope의 곱 구조를 맞추지 못했다.
- `cos(2πx)` + linear + 중앙 bump 조합은 rough trend 일부만 설명한다.
- 실패 원인은 “bump가 있는가?”가 아니라 **bump의 위치, 폭, carrier frequency, product form을 동시에 맞추지 못한 것**이다.

## 4. borderline 사례

### 4.1 `HBENCH_STRICT_V2_002` — Fourier 항 일부 누락

| item | value |
|---|---|
| PDE | heat |
| candidate family | `curated_fourier_robin` |
| true f | `(2)*(0.6 sin(πx) + 1.4 cos(πx) + 1.4 sin(2πx) - 0.2 cos(2πx) - 0.9 sin(3πx) + 2.5 cos(3πx) - 1.2 sin(4πx) - 0.7 cos(4πx))` |
| clean recovered f | `1.48879*sin(πx) - 1.34107*sin(3πx) + 4.2921*cos(πx)` |
| shape corr | 0.8889 |
| f_nmse | 0.2142 |

특징:

- 전체 개형은 꽤 맞았지만, true f의 `sin(2πx)`, `cos(2πx)`, `cos(3πx)`, `sin(4πx)`, `cos(4πx)` 같은 세부 Fourier 항이 빠졌다.
- 그래서 shape correlation은 높지만 f_nmse는 0.20을 조금 넘는다.
- 이는 catastrophic failure가 아니라 **저차/소수 항으로 compressed approximation한 경우**다.

### 4.2 `HBENCH_STRICT_V2_025` — high-frequency Fourier + shifted polynomial 누락/대체

| item | value |
|---|---|
| PDE | heat |
| candidate family | `mixed_fourier_poly` |
| true f | `(8)*((1.2729953)*((-1.9026454*cos(πx) + 0.90638401*sin(5πx)) + (-1.1844551*(x - 0.5) + 1.4166912*(x - 0.5)^2)))` |
| clean recovered f | `-31.298*x + 54.7611*x^2 + 3.60947*tanh(50*(x-0.5))` |
| shape corr | 0.8713 |
| f_nmse | 0.2326 |

특징:

- true f는 low-frequency `cos(πx)`, high-frequency `sin(5πx)`, shifted polynomial의 합이다.
- recovered f는 polynomial과 sharp tanh step으로 전체 trend를 맞췄지만, `sin(5πx)` 세부 진동을 직접 잡지는 못했다.
- 개형은 맞지만 high-frequency detail 때문에 f_nmse가 상승했다.

## 5. 잘 맞은 사례와 비교하면 보이는 차이

잘 맞은 clean base 사례는 다음과 같다.

| problem | family | true family | shape corr | f_nmse | 관찰 |
|---|---|---|---:|---:|---|
| `HBENCH_STRICT_V2_026` | heat | `smooth_step` | 0.9724 | 0.0141 | step-like monotone 구조는 Fourier/constant 조합으로도 안정적으로 근사됨 |
| `HBENCH_STRICT_V2_168` | heat | `polynomial` | 0.9929 | 0.0128 | global smooth polynomial 구조는 잘 복원됨 |
| `WBENCH_STRICT_V2_032` | wave | `mixed_bump_fourier` | 0.9920 | 0.0157 | bump가 있어도 dominant low/global Fourier trend가 있으면 잘 맞음 |

비교 포인트:

- **smooth/global 구조**는 LLM 후보가 정확한 closed form을 내지 않아도 optimizer가 좋은 approximation을 찾는다.
- **localized bump 자체**가 항상 실패 원인은 아니다. `WBENCH_STRICT_V2_032`처럼 global Fourier 성분이 강하거나 전체 개형이 저차 basis로 설명되면 잘 맞는다.
- 진짜 어려운 것은 **localized + oscillatory + off-center + product-form**이 동시에 있는 경우다.

## 6. full-200 non-LLM baseline에서 보이는 broader hard families

아래는 LLM clean all-200 결과가 아니라, deterministic `weak_top5` baseline으로 전체 strict_v2 200개를 본 보조 분석이다. clean LLM 성능으로 해석하면 안 되지만, 어떤 함수 family가 dictionary/weak-form 검색에 일반적으로 어려운지는 보여준다.

failure 기준: `shape_corr < 0.70` 또는 `f_nmse > 0.50`.

| candidate family | total | weak_top5 failures | failure rate |
|---|---:|---:|---:|
| `rational` | 16 | 16 | 1.00 |
| `multi_gaussian` | 12 | 12 | 1.00 |
| `curated_fourier_robin` | 3 | 3 | 1.00 |
| `polynomial` | 20 | 19 | 0.95 |
| `single_gaussian` | 11 | 10 | 0.91 |
| `mixed_all` | 23 | 19 | 0.83 |
| `mixed_bump_fourier` | 20 | 15 | 0.75 |
| `smooth_step` | 3 | 2 | 0.67 |
| `localized_oscillation` | 28 | 18 | 0.64 |
| `fourier_low` | 26 | 16 | 0.62 |
| `mixed_fourier_poly` | 30 | 17 | 0.57 |
| `fourier_high` | 8 | 3 | 0.38 |

주의할 점:

- 이 표는 LLM 결과가 아니라 weak dictionary baseline 결과다.
- 그래도 `rational`, `multi_gaussian`, `single_gaussian`, `mixed_all`처럼 **basis family가 dictionary에 정확히 들어가야 하는 구조**가 넓게 어렵다는 신호를 준다.
- 반대로 clean LLM pilot에서는 `polynomial`을 잘 맞춘 사례가 있으므로, weak_top5의 polynomial failure를 LLM failure로 일반화하면 안 된다.

## 7. 정리: 못 찾는 f의 공통 패턴

현재 evidence 기준으로 실패 특성은 다음 순서로 강하다.

1. **국소 진동 곱 구조**  
   `exp(-((x-c)/w)^2) * sin/cos(k*pi*x)`를 하나의 product feature로 제안하지 않으면 pure Fourier나 pure bump로는 잘 안 맞는다.

2. **off-center localization**  
   center가 `0.5`가 아니라 `0.16`, `0.20`처럼 boundary 근처일 때, 중앙 bump prior에 끌리면 실패한다.

3. **center/width/frequency 동시 추정 필요**  
   계수 fitting만으로는 center `c`, width `w`, carrier frequency `k`를 바꿀 수 없다. 후보 생성 단계에서 이 parameterized 구조가 충분히 들어가야 한다.

4. **high-frequency detail omission**  
   개형 corr는 높아도 `sin(5πx)` 같은 세부 항을 빼면 f_nmse가 0.20 이상으로 남는다.

5. **PDE trajectory metric만으로는 위험**  
   forward solution이 어느 정도 맞아도 `f(x)`의 위치/폭/부호가 틀릴 수 있다. 따라서 dense-grid `f` shape correlation, f_nmse, sign/extrema metrics를 계속 봐야 한다.

## 8. 다음 실험에서 확인해야 할 점

clean benchmark를 유지하려면 정답 family를 prompt에 직접 넣으면 안 된다. 다만 누설 없이 실패를 줄이려면 다음처럼 할 수 있다.

1. **generic localized-product search를 알고리즘 쪽에 넣기**  
   정답 generator family 이름이나 center 목록을 알려주지 않고, 일반적인 후보군으로
   `Gaussian(c,w) * sin(kπx)`, `Gaussian(c,w) * cos(kπx)`를 넓은 grid/random search로 생성한다.

2. **center/width를 fixed coefficient가 아니라 구조 parameter로 탐색**  
   실패 사례는 coefficient만 키워서는 해결되지 않는다. `c`, `w`, `k` 후보 탐색이 필요하다.

3. **failure mining을 all-200 clean LLM으로 다시 수행**  
   현재 clean LLM은 8문제 pilot뿐이다. all-200에서 non-leaky prompt로 실행하면 failure family 통계가 더 정확해진다.

4. **metric은 f 원함수 기준으로 유지**  
   `nmse_ood`/trajectory score만 보지 말고 `shape_corr`, `f_nmse`, sign agreement, argmax/argmin error를 함께 봐야 한다.

## 9. 한 줄 요약

clean base prompt가 못 찾은 forcing term은 **왼쪽 boundary 근처에 국소화된 Gaussian envelope와 고주파 sin/cos carrier가 곱해진 localized oscillation**이었다. heat의 일부 Fourier/mixed case는 완전 실패라기보다 고주파 세부항 누락으로 f_nmse가 조금 높아진 borderline이다.
