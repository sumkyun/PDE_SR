# g(t) Robin boundary benchmark generation report

## 결론

- `/home/sum/Document/PDESR2/Robin_gt_data`의 시간 의존 Robin 경계 소스 방식을 참고해, PDESR strict benchmark 생성기에 `g`가 상수가 아니라 `g(t)`인 모드를 추가했다.
- 기존 strict benchmark 기준은 유지했다: 같은 strict counterfactual gate, 같은 `f_scale` 스케줄, 같은 solver-trace derivative/SR CSV 생성, 같은 no-overwrite root 원칙을 사용했다.
- 검증용 g(t) 데이터셋을 새 benchmark root에 생성했다.
  - Heat: `data/benchmarks/strict_v3_diverse_g_time_smoke/heat` — accepted 2개
  - Wave: `data/benchmarks/strict_v3_diverse_g_time_smoke/wave` — accepted 2개

## PDESR2에서 참고한 기준

참고 파일:

- `/home/sum/Document/PDESR2/Robin_gt_data/test_06_01_wave_1D_test.py`
- `/home/sum/Document/PDESR2/Robin_gt_data/data/json/ID_01.json`

PDESR2의 핵심 형태:

```text
s_left * u_x(0) + lambda_left * u(0) = g_left(t)
s_right * u_x(L) + lambda_right * u(L) = g_right(t)
```

PDESR2 예시는 left boundary에 Fourier-in-time 형태의 `g_left(t)`를 쓰고 right boundary는 `0.0`으로 둔다. 이번 PDESR strict benchmark 버전에서는 기존 benchmark가 `g_left == g_right` shared boundary를 gate로 검사하므로, 기존 기준을 보존하기 위해 `g_left(t) == g_right(t)`인 shared time function으로 생성했다.

## 새 g(t) 생성 방식

새 CLI 옵션:

```bash
--boundary-g-mode time_fourier
```

생성되는 함수 형태:

```text
g(t) = g0 + Σ_k [a_k * sin(k*pi*t) + b_k * (cos(k*pi*t) - 1)]
```

이렇게 만든 이유:

- `g(0) = g0`가 보장된다.
- 기존 random scalar `g0`를 그대로 초기조건 생성에 사용할 수 있다.
- 시간에 따라 실제로 변하는 smooth Fourier `g(t)`가 된다.
- solver substep마다 현재 시간의 `g(t)`를 Robin projection에 적용한다.

## 생성한 데이터

공통 설정:

- strict version: `strict_v3_diverse`
- candidate cache: 기존 strict_v3 diverse 후보 사용
- preprocess: enabled, SR CSV는 solver-captured `u_t/u_tt`, `u_xx`, Robin trace 기반
- boundary mode: `time_fourier`
- `f_scale` schedule: 기존 기본값 `1,2,4,8`

### Heat

Root:

```text
data/benchmarks/strict_v3_diverse_g_time_smoke/heat
```

생성 명령:

```bash
uv run --with-requirements requirements.txt python gen_data/generate_strict_benchmarks.py \
  --equation heat \
  --strict-version strict_v3_diverse \
  --candidate-json data/benchmarks/strict_v3_diverse_300x2/f_candidates.json \
  --data-root data/benchmarks/strict_v3_diverse_g_time_smoke/heat \
  --prefix HSTRICTV3DGT \
  --target-count 2 \
  --candidate-count 80 \
  --seed 20260609 \
  --boundary-g-mode time_fourier \
  --preprocess \
  --overwrite
```

결과:

- accepted: 2
- rejected: 15
- accepted cases:
  - `HSTRICTV3DGT_GSQRTSGLOB_0001`
  - `HSTRICTV3DGT_GSTEPSLOC_0002`

### Wave

Root:

```text
data/benchmarks/strict_v3_diverse_g_time_smoke/wave
```

생성 명령:

```bash
uv run --with-requirements requirements.txt python gen_data/generate_strict_benchmarks.py \
  --equation wave \
  --strict-version strict_v3_diverse \
  --candidate-json data/benchmarks/strict_v3_diverse_300x2/f_candidates_wave_disjoint_after_heat.json \
  --data-root data/benchmarks/strict_v3_diverse_g_time_smoke/wave \
  --prefix WSTRICTV3DGT \
  --target-count 2 \
  --candidate-count 80 \
  --seed 20260609 \
  --boundary-g-mode time_fourier \
  --preprocess \
  --overwrite
```

결과:

- accepted: 2
- rejected: 29
- accepted cases:
  - `WSTRICTV3DGT_GCHIRPSGLOB_0001`
  - `WSTRICTV3DGT_GFOURSMIX_0002`

## 검증 결과

실행한 검증:

```bash
uv run --with pytest --with-requirements requirements.txt python -m pytest \
  tests/test_strict_smoke_outputs.py \
  tests/test_strict_v3_diverse_generation.py \
  tests/test_strict_v3_runner_derivative_source.py \
  -q
```

결과:

```text
15 passed in 0.39s
```

생성 root 검증:

```bash
uv run --with-requirements requirements.txt python scripts/verify_strict_smoke.py \
  --verify-only \
  --smoke-root data/benchmarks/strict_v3_diverse_g_time_smoke \
  --strict-version strict_v3_diverse \
  --target-count 2 \
  --preprocess
```

결과:

```json
{
  "ok": true,
  "legacy_status_unchanged": true,
  "reports": [
    {"equation": "wave", "accepted_count": 2, "problem_count": 2},
    {"equation": "heat", "accepted_count": 2, "problem_count": 2}
  ]
}
```

추가 확인:

- 각 accepted metadata의 `generation.boundary_g.mode`는 `time_fourier`, `schema_version`은 `1`.
- 각 boundary SR diagnostics의 `g.mode`도 `time_fourier`, `schema_version`은 `1`.
- ID 구간의 Robin trace error는 floating-point 수준이었다.
  - Heat examples: `g_avg_abs_err_id` ≈ `3.97e-15`, `6.35e-16`
  - Wave examples: `g_avg_abs_err_id` ≈ `3.43e-16`, `1.91e-15`


## Boundary schema contract

이번 추가분에서 시간 의존 경계의 canonical source는 다음으로 고정했다.

```text
generation.boundary_g
```

호환성 때문에 `parameters.g_left/g_right`는 남겼지만, `time_fourier` 모드에서는 `g(0)` 초기값 alias일 뿐이다. `scripts/verify_strict_smoke.py`도 이를 검증한다.

- `generation.boundary_g.schema_version == 1`
- `generation.boundary_g.canonical_path == "generation.boundary_g"`
- `parameters.g_left/g_right/g_left_initial/g_right_initial == generation.boundary_g.initial`
- top-level `g.g_left.python` / `g.g_right.python`이 canonical expression과 일치
- SR boundary JSON에서 `g_gt_left/g_gt_right`는 time-dependent 모드일 때 `null`, expression 필드가 canonical expression과 일치

## Full 300x2로 확장할 때

이번에는 빠른 검증 가능한 2+2 corpus를 생성했다. 같은 기준으로 full 300x2를 만들려면 위 명령에서 다음만 늘리면 된다.

- `--target-count 300`
- Heat candidate count: 기존과 동일하게 `--candidate-count 3000`
- Wave candidate count: 기존과 동일하게 `--candidate-count 2700`
- data root는 예: `data/benchmarks/strict_v3_diverse_g_time_300x2/{heat,wave}`

strict gate를 약화하지 않고 candidate budget만 늘리는 방식이다.
