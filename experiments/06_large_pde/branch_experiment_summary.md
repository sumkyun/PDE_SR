# Branch별 06_large_pde 실험 정리

- 작성 시각: `2026-06-25T14:16:23`
- 현재 브랜치: `feature/gt-experiment-20260625`
- 주의: `experiments/06_large_pde/outputs/`의 결과 파일은 git ignore 대상인 로컬 산출물이다. 따라서 아래 결과는 “현재 작업트리에 남아 있는 실행 결과”를 함께 근거로 삼았다.
- 또 `pde_parameter`, `feature/fxt-runner-plan-20260624`, `feature/gt-experiment-20260625`는 현재 같은 커밋 `479a996`을 가리키고 있고, `feature/gt-experiment-20260625`에는 추가 uncommitted 변경/데이터/리포트가 있다.

## 브랜치/커밋 현황

| branch | commit | last date | subject |
|---|---|---|---|
| `clean/large-pde-only-20260624` | `b31fd63` | `2026-06-24 18:05:54 +0900` | Keep experiment datasets beside the active runner |
| `feature/fxt-runner-plan-20260624` | `479a996` | `2026-06-24 19:42:38 +0900` | Record fxt interview decisions before implementation review |
| `feature/gt-experiment-20260625` | `479a996` | `2026-06-24 19:42:38 +0900` | Record fxt interview decisions before implementation review |
| `main` | `8231c18` | `2026-06-24 17:01:41 +0900` | first commit |
| `pde_parameter` | `479a996` | `2026-06-24 19:42:38 +0900` | Record fxt interview decisions before implementation review |

```text
* 479a996 (HEAD -> feature/gt-experiment-20260625, pde_parameter, feature/fxt-runner-plan-20260624) Record fxt interview decisions before implementation review
* 0a6c12d Plan time-dependent forcing recovery before expanding targets
* 3610a92 Keep LLM evolution running across invalid proposals
* b31fd63 (origin/clean/large-pde-only-20260624, clean/large-pde-only-20260624) Keep experiment datasets beside the active runner
* 4e64d6e Keep only the active large-PDE experiment path
* 8231c18 (origin/main, main) first commit
* 272df77 dd
* 2cbce29 Prevent prompt leakage in PDE symbolic search
* 1e3dea0 Expand single-case LLM log analysis to every iteration
* f92113b Diagnose one heat LLM formula miss from logs
* e38a685 Run strict_v3 heat LLM evolution with env key
* 41ec320 Report top-effect heat counterfactuals with fixed notation
```

현재 작업트리 dirty 상태:

```text
M experiments/06_large_pde/README.md
 M experiments/06_large_pde/large_pde_adapter.py
 M experiments/06_large_pde/run.py
 M tests/test_large_pde_adapter.py
?? experiments/06_large_pde/data/05_fxt_benchmark_ladder/
```

## 실험별로 무엇을 찾는가

| 실험/브랜치 | 찾는 대상 | 찾지 않는 것 / 주의 |
|---|---|---|
| `main` | 실행 패키지/adapter 기준선. 별도 symbolic discovery 결과 없음. | 결과 비교 기준 브랜치일 뿐, 새 함수 회복 실험 브랜치는 아님. |
| `clean/large-pde-only-20260624` | 실험 폴더/데이터 구조 정리. | 함수나 PDE 계수 discovery 자체를 주장하지 않음. |
| `pde_parameter` f(x) | 내부 source 함수 `f(x)`와 PDE 계수 `c_u_xx`, `c_u`, `c_source`. | `c_source`는 fitted `f`의 amplitude와 같이 해석해야 함. |
| `feature/fxt-runner-plan-20260624` | 시간 의존 내부 source `f(x,t)`와 PDE 계수 `c_u_xx`, `c_u`, `c_source`. | raw data/truth/Fourier/pi/frequency 힌트 없이 템플릿만 LLM이 제안. |
| `feature/gt-experiment-20260625` g(t) | 좌측 Robin boundary forcing `g(t)`와 PDE 계수 `alpha`, `beta`. | 내부 source `f(x,t)`를 찾는 실험이 아님. PDE는 `u_t = alpha*u_xx + beta*u`. |
| `feature/gt-experiment-20260625` strict f(x,t) ladder | 내부 source `f(x,t)`와 PDE 계수 `c_u_xx`, `c_u`, `c_source`. | boundary `g(t)`와 섞지 않음. |

## 1. `main`

- 찾는 대상: 없음. 실험 실행 패키지와 adapter 기준선을 둔 브랜치.
- 역할: 최초 기준 브랜치. `experiments/06_large_pde` 스켈레톤, adapter/baseline/smoke-gate 수준의 실험 패키지가 있었음.
- 브랜치별 실행 결과: 현재 로컬 결과 파일 중 `main` 커밋만으로 생성됐다고 식별되는 LLM/evolve 결과는 없음.
- 이후 브랜치에서 이 기준을 정리하고 직접잔차 기반 LLM 실험으로 확장함.

## 2. `clean/large-pde-only-20260624`

- 찾는 대상: 없음. 함수 회복보다 실험 패키지/데이터 폴더 구조 정리가 목적.
- 목적: 레거시/잡다한 루트 파일을 제거하고 `experiments/06_large_pde` 중심의 self-contained 실험 패키지로 정리.
- 데이터 구조: `data/01_high_resolution_id01`, `data/02_validation_06_24`, `data/03_validation_06_24_regenerated`, `data/04_validation_06_24_g`를 numbered dataset 형태로 정리.
- 실험 성격: 코드/데이터 정리 브랜치. LLM discovery 성능을 새로 주장하는 브랜치가 아니라, 이후 실험을 위한 실행 기반/데이터 구조를 만든 브랜치.
- 결과: 수치 결과보다는 패키징 결과가 산출물. 이후 브랜치의 결과는 이 구조 위에서 실행됨.

## 3. `pde_parameter`

- 찾는 대상: 내부 source `f(x)`와 PDE 계수 `c_u_xx`, `c_u`, `c_source`를 동시에 찾음.
- 목적: `f`만 찾는 방식에서 벗어나 PDE 계수까지 함께 맞추는 direct-residual fitting으로 전환.
- 피팅 모델: `u_t = c_u_xx*u_xx + c_u*u + c_source*f_template(x)` 또는 이후 `f_template(t,x)`.
- pass 기준: template-only path에서 `pde_residual_max_abs < 1e-8`.
- 중요한 해석: `c_source`는 effective coefficient라서 fitted `f`의 amplitude와 함께 해석해야 함.

#### f(x) high-resolution / validation evolve 결과

| dataset/result | problem | target | iter | pass | residual max | c_u_xx/alpha | c_u/beta | c_source | candidate f |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `01_high_resolution_id01_ID_01_evolve_summary.json` | ID_01 | fx | 20 | False | 3.635329e-02 | -4.480055e-03 | 2.128006e-01 | 5.164614e-02 | `np.cos(5.37150986906 * x) * np.exp(-2.28179177449 * x)` |
| `02_validation_06_24_ID_01_evolve_summary.json` | ID_01 | fx | 1 | True | 3.182871e-14 | 1.000000e-02 | 3.000000e-02 | 1.136558e-02 | `3.519398808 * np.sin(1 * x) + -4.14876883149e-16 * np.cos(-0.872524150624 * x)` |
| `02_validation_06_24_ID_02_evolve_summary.json` | ID_02 | fx | 1 | True | 5.776629e-15 | 1.000000e-02 | 3.000000e-02 | -2.098021e-03 | `-9.53279259131 * np.exp(-1 * x)` |
| `02_validation_06_24_ID_03_evolve_summary.json` | ID_03 | fx | 1 | True | 5.846018e-15 | 1.000000e-02 | 3.000000e-02 | -2.301724e-03 | `np.power(x, 2) * -8.68913934567` |

해석:
- `01_high_resolution_id01`의 ID_01은 20회까지 돌렸지만 strict residual 기준 통과 실패. best residual max `3.64e-02`, 계수도 `c_u_xx=-0.00448`, `c_u=0.2128`로 정답형과 멀어짐.
- `02_validation_06_24`의 3개 ID는 모두 1회 만에 통과. `c_u_xx≈0.01`, `c_u≈0.03`까지 같이 맞음.
- 따라서 단순 validation 데이터에서는 direct residual + LLM template가 작동했지만, high-resolution active case는 당시 prompt/search로는 실패.

## 4. `feature/fxt-runner-plan-20260624`

- 찾는 대상: 시간 의존 내부 source `f(x,t)`와 PDE 계수 `c_u_xx`, `c_u`, `c_source`.
- 목적: 기존 `f(x)` 전용 경로를 `f(x,t)` source discovery로 확장하기 위한 프롬프트/러너 계획과 초기 구현 방향 정리.
- 중요한 프롬프트 원칙: raw samples, Fourier/frequency/pi 힌트, truth leakage 없이 `x`, `t`, `params[i]`, 허용 primitive만 제공.
- 결과 산출물: `plan_fxt.md` 및 `03_validation_06_24_regenerated` f(x,t) 3-case 실행 결과.

#### 초기 f(x,t) regenerated validation 결과

| dataset/result | problem | target | iter | pass | residual max | c_u_xx/alpha | c_u/beta | c_source | candidate f |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `03_validation_06_24_regenerated_ID_01_evolve_fxt_summary.json` | ID_01 | fxt | 3 | True | 3.469447e-17 | 1.000000e-02 | 3.000000e-02 | 4.000000e-02 | `np.exp(-1 * t) * np.sin(1 * x)` |
| `03_validation_06_24_regenerated_ID_02_evolve_fxt_summary.json` | ID_02 | fxt | 4 | True | 2.659331e-15 | 1.000000e-02 | 3.000000e-02 | 2.000000e-02 | `np.exp(-1 * x) * np.power(t, 2)` |
| `03_validation_06_24_regenerated_ID_03_evolve_fxt_summary.json` | ID_03 | fxt | 2 | True | 5.898060e-17 | 1.000000e-02 | 3.000000e-02 | -4.000000e-02 | `np.power(x, 2) * np.sin(-1 * t)` |

해석:
- 3개 regenerated f(x,t) validation은 모두 strict residual 기준 통과.
- 이 결과는 “쉬운 f(x,t) 구조”에서는 프롬프트/러너가 동작함을 보였지만, 벤치마크 난이도 검증이 부족해서 이후 더 엄격한 ladder benchmark가 필요해졌음.

## 5. `feature/gt-experiment-20260625` / 현재 작업트리

- 찾는 대상은 두 갈래다: (A) boundary forcing `g(t)` + PDE 계수 `alpha,beta`, (B) 내부 source `f(x,t)` + PDE 계수 `c_u_xx,c_u,c_source`.
- 브랜치 포인터 자체는 `479a996`으로 `pde_parameter`, `feature/fxt-runner-plan-20260624`와 같지만, 현재 작업트리에는 이후 g(t) 및 f(x,t) benchmark 변경이 uncommitted 상태로 존재.
- 목적 A: boundary forcing `g(t)` 실험. interior source `f`와 섞지 않고, 좌측 Robin boundary residual을 직접 맞춤.
- 목적 B: 더 유효한 f(x,t) benchmark ladder 9개 생성 및 LLM evolve 실험.

### 5-A. g(t) boundary 실험

- 찾는 대상: 좌측 Robin boundary forcing `g(t)`와 PDE 계수 `alpha`, `beta`.
- 찾지 않는 것: 내부 source `f(x,t)` 또는 `f(x)`가 아니다. 이 데이터의 PDE 내부식은 `u_t = alpha*u_xx + beta*u`이고, source 함수는 boundary에만 `g(t)`로 들어간다.
- 데이터: `data/04_validation_06_24_g` 3개 ID.
- 평가용 truth 함수식:
  - ID_01: `g(t) = 2 * sin(t)`
  - ID_02: `g(t) = exp(-t)`
  - ID_03: `g(t) = t**2`
- 피팅 모델: interior `u_t - (alpha*u_xx + beta*u)`, boundary `u(0,t)+u_x(0,t)-g_template(t)`를 함께 사용.
- 결과: 3/3 통과. PDE 계수 `alpha≈0.01`, `beta≈0.03`도 같이 맞음.

#### LLM evolve g(t) 결과

| dataset/result | problem | 찾는 함수 truth | iter | pass | PDE max | left boundary max | alpha | beta | fitted g(t) |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `ID_01_evolve_gt_summary.json` | ID_01 | `2 * sin(t)` | 1 | True | 1.387779e-16 | 1.284593e-02 | 1.000000e-02 | 3.000000e-02 | `-2.10108006866 * np.sin(-0.86673915211 * t) + -0.0128459291899 * np.cos(-4.409306371 * t)` |
| `ID_02_evolve_gt_summary.json` | ID_02 | `exp(-t)` | 1 | True | 1.110223e-16 | 1.059308e-02 | 1.000000e-02 | 3.000000e-02 | `1.00310551759 * np.exp(-0.934432564588 * t)` |
| `ID_03_evolve_gt_summary.json` | ID_03 | `t**2` | 2 | True | 5.551115e-17 | 4.374153e-03 | 1.000000e-02 | 3.000000e-02 | `-476.630457334 * np.cos(0.0625051355626 * t) + 476.626341928` |

#### g(t) control-template batch 결과

| problem | 찾는 함수 truth | pass | PDE max | left boundary max | alpha | beta | fitted g(t) |
|---|---|---|---:|---:|---:|---:|---|
| ID_01 | `2 * sin(t)` | True | 1.387779e-16 | 1.354071e-02 | 1.000000e-02 | 3.000000e-02 | `2.13116594471 * np.sin(0.858759475579 * t)` |
| ID_02 | `exp(-t)` | True | 1.110223e-16 | 1.059308e-02 | 1.000000e-02 | 3.000000e-02 | `1.00310551759 * np.exp(-0.934432564588 * t)` |
| ID_03 | `t**2` | True | 5.551115e-17 | 6.508391e-04 | 1.000000e-02 | 3.000000e-02 | `0.931678346183 * np.power(t, 2.04211877311)` |

### 5-B. strict f(x,t) benchmark ladder 생성/검증

- 찾는 대상: 내부 source `f(x,t)`를 복원할 수 있는 유효 benchmark 데이터셋 자체. 여기서는 LLM 결과가 아니라 데이터셋 validity를 검증한다.
- 데이터: `data/05_fxt_benchmark_ladder` 9개 ID.
- benchmark validity gate: expression quality, forced-vs-zero effect, numerics, recovery, f-u nontriviality, diversity.
- 검증 결과: `generate_fxt_ladder.py --verify-only` 기준 `accepted_count=9`, `all_gates_verified=true`.
- 테스트: `tests/test_large_pde_adapter.py` 26개 통과.

### 5-C. strict f(x,t) benchmark ladder LLM evolve 결과

- 찾는 대상: 내부 source `f(x,t)`와 PDE 계수 `c_u_xx`, `c_u`, `c_source`.
- 전체 결과: `2/9` 통과.
- 총 iteration: `361`, valid fit attempts: `352`.
- 결과 파일:
  - `outputs/reports/20260625T1402_fxt_ladder_llm_evolve_report.md`
  - `outputs/reports/20260625T1402_fxt_ladder_coefficient_trace_report.md`

| ID | truth f(x,t) | iter | pass | residual max | c_u_xx | c_u | c_source | fitted f |
|---|---|---:|---|---:|---:|---:|---:|---|
| ID_01 | `1.2 * sin(1.7 * x) * exp(-0.8 * t)` | 2 | True | 6.572520e-14 | 1.000000e-02 | 3.000000e-02 | 9.600000e-01 | `np.sin(1.7 * x) * np.exp(-0.8 * t)` |
| ID_02 | `1.0 * cos(2.1 * x) * (0.6 + 0.4 * t)` | 50 | False | 1.384313e-02 | 1.000789e-02 | 3.088944e-02 | 4.937496e-01 | `np.exp(0.497920564531 * t) * np.cos(-2.0981452054 * x + -0.00143015188024)` |
| ID_03 | `1.1 * exp(-1.2 * x) * sin(1.4 * t + 0.2)` | 9 | True | 1.504930e-11 | 1.000000e-02 | 3.000000e-02 | 8.800000e-01 | `np.cos(-1.4 * t + 1.37079632679) * np.exp(-1.2 * x)` |
| ID_04 | `0.8 * sin(1.3 * x) + 0.7 * cos(1.1 * t)` | 50 | False | 4.959088e-02 | 9.986489e-03 | 6.946520e-03 | 5.819440e-01 | `np.cos(-1.06350947401 * t) + np.sin(1.40465804121 * x)` |
| ID_05 | `0.9 * exp(-0.7 * x) * (0.5 + sin(1.2 * t)) + 0.4 * pow(x, 1.5)` | 50 | False | 2.617857e-01 | 9.928713e-03 | 3.942128e-02 | 8.893797e-01 | `np.power(x, -0.0367516616395) * np.sin(0.79705080361 * t + 0.423802699138)` |
| ID_06 | `0.7 * sin(1.4 * x + 0.8 * t) + 0.5 * cos(2.0 * x - 0.6 * t)` | 50 | False | 7.632238e-02 | 1.001750e-02 | 4.567431e-02 | -5.971150e-03 | `105.400783213 * np.exp(--0.431148450191 * t) * np.cos(1.65397504718 * x + 2.42510771218)` |
| ID_07 | `(0.8 + 0.5 * sin(1.3 * t)) * (sin(1.7 * x) + 0.4 * cos(2.5 * x))` | 50 | False | 2.723792e-01 | 9.933483e-03 | -3.137189e-02 | 4.674368e-01 | `np.cos(1.481036599 * x) * np.power(t, 0.228357047917) + np.sin(2.01206271138 * x) * np.exp(0.43806245297 * t)` |
| ID_08 | `0.85 * (sin(2.2 * x * t + 0.3 * t) + 0.45 * cos(2.7 * x + 1.1 * t)) * exp(-0.4 * t)` | 50 | False | 3.444684e-01 | 9.966095e-03 | -1.802905e-01 | 1.592781e-01 | `np.power(x, -0.11211252237) * np.power(t, 0.0448153038224) + np.sin(-1.12665686387 * x + 2.97715842985 * t)` |
| ID_09 | `(sin(1.6 * x + 0.7 * t) + 0.4 * exp(-0.8 * x)) * (0.6 + 0.3 * cos(1.5 * t))` | 50 | False | 1.865781e-01 | 9.983108e-03 | 8.385003e-02 | -7.954918e-01 | `np.sin(1.05098612178 * t + -1.90734483527) * np.cos(1.34121956347 * x + -0.936136264601)` |

해석:
- ID_01, ID_03은 strict direct residual 기준을 통과했고, `c_u_xx≈0.01`, `c_u≈0.03`까지 같이 맞음.
- ID_02, ID_04~ID_09는 50회 budget 내 통과 실패. 일부는 `c_u_xx`는 근처지만 `f` 구조가 틀려 `c_u`, `c_source`가 보정 계수처럼 흔들림.
- 결론적으로 현재 LLM prompt/evolution은 단순 separable f(x,t)는 맞추지만, additive/mixed/composed 구조를 안정적으로 찾지는 못함.

## 전체 결론

1. `clean/large-pde-only-20260624`는 실험 구조 정리 브랜치다.
2. `pde_parameter`는 “f만 맞추는 방식”을 폐기하고 PDE 계수까지 direct residual로 같이 맞추는 방향을 만든 브랜치다.
3. `feature/fxt-runner-plan-20260624`는 f(x,t) 확장을 계획/초기 검증한 브랜치이며 쉬운 3-case는 3/3 통과했다.
4. `feature/gt-experiment-20260625` 현재 작업트리에서는 g(t) boundary 3/3 통과, strict f(x,t) ladder는 2/9 통과했다.
5. 다음 개선 방향은 f(x,t)에서 additive/product/composition 구조를 더 잘 탐색하게 만드는 prompt/evolution 전략이다. 단, truth leakage나 Fourier/pi/frequency 힌트는 계속 금지해야 한다.

## 근거 파일 목록

- branch/commit: `git for-each-ref`, `git log --oneline --decorate --graph --all`
- f(x) results: `outputs/reports/01_high_resolution_id01_ID_01_evolve_summary.json`, `outputs/reports/02_validation_06_24_ID_*_evolve_summary.json`
- f(x,t) regenerated results: `outputs/reports/03_validation_06_24_regenerated_ID_*_evolve_fxt_summary.json`
- g(t) results: `outputs/reports/ID_0*_evolve_gt_summary.json`, `outputs/reports/batch_gt_direct_residual_summary.json`
- strict f(x,t) ladder results: `outputs/reports/20260625T1402_fxt_ladder_llm_evolve_report.md`, `outputs/reports/20260625T1402_fxt_ladder_coefficient_trace_report.md`
- benchmark validity: `data/05_fxt_benchmark_ladder/summary.json`, `generate_fxt_ladder.py --verify-only`
