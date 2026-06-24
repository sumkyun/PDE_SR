# g(t) Robin 벤치마크 제작 방식 정리

## 최종 산출물

저장 위치:

```text
data/benchmarks/strict_v3_diverse_g_time_300x2/heat
data/benchmarks/strict_v3_diverse_g_time_300x2/wave
```

최종 수량:

| Equation | Accepted | JSON | 2D CSV | SR dirs | 비고 |
|---|---:|---:|---:|---:|---|
| Heat | 300 | 300 | 600 | 300 | primary run으로 완료 |
| Wave | 300 | 300 | 600 | 300 | primary 278 + quota replay 22 |

최종 검증 결과:

```text
scripts/verify_strict_smoke.py --verify-only ... --target-count 300
ok: true
heat accepted_count: 300
wave accepted_count: 300
```

추가 직접 검증:

```text
Heat/Wave candidate overlap: 0
Heat all g(t) non-constant time_fourier: true
Wave all g(t) non-constant time_fourier: true
Heat max f-u corr: 0.9841412793407734
Wave max f-u corr: 0.983700692412118
Heat min f-u residual: 0.1773864208374073
Wave min f-u residual: 0.1798136472793976
Wave final max pairwise forcing-shape similarity: 0.9838384125139543 < 0.985
```

## 목적

기존 `strict_v3_diverse` benchmark는 Robin 경계 조건의 `g`를 상수로 두고 만들었다. 이번 버전은 `/home/sum/Document/PDESR2/Robin_gt_data`의 시간 의존 Robin source를 참고해서 `g(t)`가 함수인 데이터를 만들되, 기존 benchmark처럼 많은 후보를 생성/순회하고 gate를 통과한 것만 채택했다.

핵심 원칙:

1. forcing 후보를 대량 생성/순회한 뒤 조건 만족 사례만 채택한다.
2. Heat/Wave 모두 `strict_v3_diverse` symbolic skeleton/diversity 기준을 유지한다.
3. Robin target만 상수 `g`에서 비상수 함수 `g(t)`로 바꾼다.
4. `f=0` counterfactual과 `f≠0` forced solution을 비교한다.
5. `f(x)`와 `u(t,x)`가 단순 affine copy처럼 너무 비슷한 경우를 reject한다.
6. SR CSV derivative target은 saved grid 후처리 finite difference가 아니라 solver trace에서 온 값을 쓴다.

## 참고한 PDESR2 기준

참고 위치:

```text
/home/sum/Document/PDESR2/Robin_gt_data/test_06_01_wave_1D_test.py
/home/sum/Document/PDESR2/Robin_gt_data/data/json/ID_01.json
```

PDESR2의 Robin 경계 형태:

```text
s_left  * u_x(0) + lambda_left  * u(0) = g_left(t)
s_right * u_x(L) + lambda_right * u(L) = g_right(t)
```

PDESR2 예시는 left boundary에 Fourier 형태의 시간 함수 `g_left(t)`를 두고 right boundary는 `0.0`으로 둔다. 이번 strict benchmark에서는 기존 shared-boundary gate를 유지하기 위해 다음처럼 만들었다.

```text
g_left(t) == g_right(t)
```

즉, PDESR2의 “시간 의존 Fourier Robin source” 아이디어는 가져오되, 기존 strict benchmark의 shared-boundary 계약은 유지했다.

## g(t) 생성 방식

`gen_data/generate_strict_benchmarks.py`에 다음 옵션을 추가했다.

```bash
--boundary-g-mode time_fourier
```

`time_fourier`의 함수 형태:

```text
g(t) = g0 + Σ_k [a_k * sin(k*pi*t) + b_k * (cos(k*pi*t) - 1)]
```

기본 설정:

```text
boundary_g_time_modes = 4
boundary_g_amp_min    = 0.15
boundary_g_amp_max    = 0.45
```

계수 생성:

```text
amp ~ Uniform(0.15, 0.45)
a_k, b_k ~ Normal(0, amp / k)
```

이 형태를 쓴 이유:

- `sin(0)=0`, `cos(0)-1=0`이므로 항상 `g(0)=g0`다.
- 기존 `random_ic_robin(...)`이 scalar `g0`로 초기조건을 만들 수 있다.
- 따라서 `t=0` 초기조건은 Robin 조건을 만족한다.
- `t>0`에서는 실제 비상수 `g(t)`가 solver에 들어간다.

Metadata의 canonical 위치:

```text
generation.boundary_g
```

호환성 때문에 `parameters.g_left/g_right`는 남겼지만, `time_fourier` 모드에서는 `g(0)` alias일 뿐이다. 실제 시간 함수는 다음을 봐야 한다.

```text
generation.boundary_g.expression
g.g_left.python
g.g_right.python
```

## 후보 생성/필터링 방식

### Heat

Heat는 기존 3000개 candidate cache를 사용했다.

```text
candidate source: data/benchmarks/strict_v3_diverse_300x2/f_candidates.json
candidate budget: 3000
accepted target: 300
actual accepted: 300
actual rejected: 853
```

### Wave

처음에는 기존 Wave용 disjoint 후보 파일을 그대로 쓰면 된다고 생각했지만, 그것은 “이전 Heat benchmark” 기준 disjoint였다. 이번 `g(t)` Heat accepted 300개와도 disjoint여야 하므로 새로 6000개 후보 cache를 만들고, 이번 Heat accepted candidate 300개를 제외했다.

```text
source candidate cache: data/benchmarks/strict_v3_diverse_g_time_300x2/f_candidates_6000.json
wave disjoint cache:   data/benchmarks/strict_v3_diverse_g_time_300x2/f_candidates_wave_disjoint_after_heat_6000.json
source candidates: 6000
excluded g(t) Heat accepted: 300
wave candidate budget after exclusion: 5700
Heat/Wave accepted candidate overlap: 0
```

Wave primary strict-quota run 결과:

```text
accepted: 278 / 300
rejected: 5422
underfilled: true
```

기존 Wave benchmark에서도 quota 보충 replay를 사용한 전례가 있으므로, `quota_shape_full` / `quota_effect_full`로만 탈락한 후보 중 22개를 replay했다. 이 replay는 diversity quota cap만 완화하고, 아래 hard gate는 다시 모두 검증했다.

```text
f=0 counterfactual effect gate
numerical stability gate
PDE recovery gate
Robin boundary gate
f-u anti-copy gate
final pairwise forcing-shape similarity gate
```

최종 Wave:

```text
primary accepted: 278
quota-relaxed replay accepted: 22
final accepted: 300
final rejected: 5400
```

## scale 선택

forcing scale schedule:

```text
1,2,4,8,16
```

각 candidate마다 작은 scale부터 시도하고, 모든 gate를 통과하는 가장 작은 scale을 채택한다. 모든 scale이 실패하면 reject한다.

## f=0 counterfactual 비교

각 candidate는 같은 IC, 같은 Robin `g(t)`, 같은 PDE parameter, 같은 grid/time setting에서 두 번 푼다.

```text
U_0 = solve(f=0)
U_f = solve(f=scaled f)
```

relative effect:

```text
effect_rel = ||U_f - U_0|| / max(||U_f||, ||U_0||, eps)
```

채택 기준:

```text
effect_rel_id       >= 0.30
effect_rel_ood      >= 0.30
effect_rel_late_ood >= 0.25
```

최종 최소값:

| Equation | min effect_id | min effect_ood | min effect_late_ood |
|---|---:|---:|---:|
| Heat | 0.30095809750617536 | 0.3259367213313902 | 0.2871425060092758 |
| Wave | 0.300494410577995 | 0.3542513896212828 | 0.27659832892174985 |

## f-u anti-copy / shape-difference gate

`f(x)`와 `u(t,x)`가 너무 비슷한 경우를 reject한다. raw magnitude가 아니라 centered spatial shape를 비교한다.

비교 profile:

```text
id_time_mean  = mean_t U_f(t,x) over ID window
id_final      = final ID slice
ood_time_mean = mean_t U_f(t,x) over full OOD solve
ood_final     = final OOD slice
```

각 profile과 `f(x)` 사이의 centered absolute correlation:

```text
corr = | <center(f), center(u_profile)> | / (||center(f)|| ||center(u_profile)||)
residual = sqrt(1 - corr^2)
```

gate:

```text
f_u_max_abs_corr       <= 0.985
f_u_min_shape_residual >= 0.15
```

최종 확인:

| Equation | max f-u corr | min f-u residual | f-u gate |
|---|---:|---:|---|
| Heat | 0.9841412793407734 | 0.1773864208374073 | pass |
| Wave | 0.983700692412118 | 0.1798136472793976 | pass |

reject reason에도 실제로 반영됐다.

```text
Heat f_u_shape_corr_too_high rejects: 55
Wave f_u_shape_corr_too_high rejects: 41
```

## 수치 안정성 / PDE recovery / boundary gate

각 attempt에서 확인한 주요 numerical gate:

```text
f_rms                  >= min_f_rms
u_rms_id               >= min_u_rms
u_max_abs              <= max_abs_u
growth_ratio           <= max_growth_ratio
recovery_rms_id        <= max_recovery_rms_id
recovery_rel_id        <= max_recovery_rel_id
recovery_rms_ood       <= max_recovery_rms_ood
g_avg_abs_err_id       <= max_g_avg_abs_err
g_side_gap_id          <= max_g_side_gap
f_u_max_abs_corr       <= max_f_u_shape_corr
f_u_min_shape_residual >= min_f_u_shape_residual
```

PDE recovery:

Heat:

```text
f_recovered = (u_t - alpha*u_xx - beta*u) / gamma
```

Wave:

```text
f_recovered = (u_tt - alpha*u_xx - beta*u) / gamma
```

`u_t`, `u_tt`, `u_xx`, Robin trace는 solver가 advance하면서 기록한 trace다. saved `t,x,u` grid를 나중에 finite difference로 다시 미분한 값이 아니다.

## 생성 명령

### Heat full

```bash
uv run --with-requirements requirements.txt python gen_data/generate_strict_benchmarks.py \
  --equation heat \
  --strict-version strict_v3_diverse \
  --candidate-json data/benchmarks/strict_v3_diverse_300x2/f_candidates.json \
  --data-root data/benchmarks/strict_v3_diverse_g_time_300x2/heat \
  --prefix HSTRICTV3DGT \
  --target-count 300 \
  --candidate-count 3000 \
  --seed 20260609 \
  --f-scale-schedule 1,2,4,8,16 \
  --boundary-g-mode time_fourier \
  --preprocess \
  --overwrite
```

### Extended candidate cache + Wave disjoint cache

```bash
uv run --with-requirements requirements.txt python gen_data/generate_strict_v3_diverse_candidates.py \
  --count 6000 \
  --seed 20260609 \
  --prefix STRICTV3D_SKEL \
  --resamples-per-skeleton 8 \
  --json-out data/benchmarks/strict_v3_diverse_g_time_300x2/f_candidates_6000.json \
  --csv-out data/benchmarks/strict_v3_diverse_g_time_300x2/f_candidates_6000.csv

uv run --with-requirements requirements.txt python experiments/03_strict_v3_diverse_3000_template_benchmark/make_wave_disjoint_candidates.py \
  --source data/benchmarks/strict_v3_diverse_g_time_300x2/f_candidates_6000.json \
  --exclude-summary data/benchmarks/strict_v3_diverse_g_time_300x2/heat/summary.json \
  --out data/benchmarks/strict_v3_diverse_g_time_300x2/f_candidates_wave_disjoint_after_heat_6000.json
```

### Wave primary full

```bash
uv run --with-requirements requirements.txt python gen_data/generate_strict_benchmarks.py \
  --equation wave \
  --strict-version strict_v3_diverse \
  --candidate-json data/benchmarks/strict_v3_diverse_g_time_300x2/f_candidates_wave_disjoint_after_heat_6000.json \
  --data-root data/benchmarks/strict_v3_diverse_g_time_300x2/wave \
  --prefix WSTRICTV3DGT \
  --target-count 300 \
  --candidate-count 5700 \
  --seed 20260609 \
  --f-scale-schedule 1,2,4,8,16 \
  --boundary-g-mode time_fourier \
  --preprocess \
  --overwrite
```

### Wave quota replay + merge

```bash
uv run --with-requirements requirements.txt python experiments/03_strict_v3_diverse_3000_template_benchmark/replay_g_time_wave_quota_rejects.py \
  --root data/benchmarks/strict_v3_diverse_g_time_300x2

uv run --with-requirements requirements.txt python experiments/03_strict_v3_diverse_3000_template_benchmark/merge_g_time_wave_quota_supplement.py \
  --root data/benchmarks/strict_v3_diverse_g_time_300x2
```

## 검증 명령

### 최종 root verifier

```bash
uv run --with-requirements requirements.txt python scripts/verify_strict_smoke.py \
  --verify-only \
  --smoke-root data/benchmarks/strict_v3_diverse_g_time_300x2 \
  --strict-version strict_v3_diverse \
  --target-count 300 \
  --f-scale-schedule 1,2,4,8,16 \
  --preprocess
```

결과:

```text
ok: true
legacy_status_unchanged: true
wave accepted_count: 300, problem_count: 300
heat accepted_count: 300, problem_count: 300
```

### 테스트 / 정적 확인

```bash
uv run --with pyright --with-requirements requirements.txt pyright \
  gen_data/generate_strict_benchmarks.py \
  scripts/verify_strict_smoke.py \
  tests/test_strict_v3_diverse_generation.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/replay_g_time_wave_quota_rejects.py \
  experiments/03_strict_v3_diverse_3000_template_benchmark/merge_g_time_wave_quota_supplement.py
```

결과:

```text
0 errors, 0 warnings, 0 informations
```

```bash
uv run --with pytest --with-requirements requirements.txt python -m pytest \
  tests/test_strict_v3_diverse_generation.py \
  tests/test_strict_smoke_outputs.py \
  -q
```

결과:

```text
15 passed
```

## 주의점

- 이번 버전은 PDESR2처럼 left만 time-dependent인 asymmetric boundary가 아니다.
- 기존 strict benchmark의 shared-boundary gate를 유지하기 위해 `g_left(t) == g_right(t)`로 만들었다.
- `parameters.g_left/g_right`는 `g(0)` alias이고, 시간 함수의 canonical source는 `generation.boundary_g`다.
- Wave는 primary run만으로 300개를 못 채웠고, 기존 benchmark 방식과 같이 quota-only reject를 replay해 22개를 보충했다.
- replay 보충에서도 effect/numeric/PDE recovery/boundary/f-u/final shape similarity gate는 완화하지 않았다.
