# 최신 실험 결과 요약

기준 결과: `experiments/11_fxt_heat_wave_100_experiments/results_v1/REPORT.md`
생성 시각: `2026-07-01T10:18:19Z`

## 실험 설정

- 대상 benchmark: `strict f(t,x) heat+wave 100-case suite`
- 총 100개 case: heat 50개, wave 50개
- source family: polynomial 26, fourier 26, localized 24, mixed 24
- 목표: 알려진 heat/wave PDE backbone 아래에서 숨은 source $q(t,x)=\gamma f(t,x)$ 복원
- metric: 주로 `q_nmse`; 낮을수록 좋음
- leakage audit: 통과
- 외부 LLM/API 호출: 없음. 이번 결과는 local baseline/upper-bound 평가임

## 핵심 결과

| 방법 | 성격 | full q NMSE mean | OOD q NMSE mean | 해석 |
|---|---:|---:|---:|---|
| `oracle_derivatives_upper_bound` | oracle upper-bound | ~0 | ~0 | oracle derivative를 쓰면 source는 완벽히 복원됨 |
| `oracle_library_upper_bound` | oracle upper-bound | 3.7e-05 | 8.1e-05 | 정답 구조에 가까운 library가 있으면 계수 fitting은 잘 됨 |
| `raw_finite_difference` | non-oracle | 0.00276 | 0.00499 | 가장 강한 non-oracle baseline. clean dense data에서는 source field를 잘 복원 |
| `counterfactual_difference_upper_bound` | evaluator upper-bound | 0.00276 | 0.00497 | forced-zero 차이를 알면 raw FD와 거의 같은 수준 |
| `generic_library_ridge` | non-oracle symbolic-ish | 6.16 | 18.86 | train은 잘 맞지만 OOD에서 크게 붕괴 |
| `smoothed_finite_difference` | non-oracle | 1.71 | 5.42 | smoothing이 오히려 source 복원을 망침, 특히 wave에서 약함 |
| `zero_source_baseline` | baseline | 1.0 | 1.0 | source를 0으로 두는 기준선 |

## 가장 중요한 관찰

1. **데이터가 깨끗하고 조밀하면 finite difference만으로도 source field는 잘 나온다.**
   `raw_finite_difference`는 full q NMSE 0.00276, q corr 0.9984로 매우 좋다.

2. **하지만 이건 symbolic discovery 성공은 아니다.**
   raw finite difference는 격자 위의 $q(t,x)$ 값을 복원할 뿐, 사람이 읽을 수 있는 수식 $f(t,x)$를 찾아주지는 않는다.

3. **generic symbolic library는 일반화가 약하다.**
   `generic_library_ridge`는 train q NMSE 0.00232로 매우 낮지만, OOD q NMSE는 18.86까지 커진다. 즉 train source residual을 잘 맞춰도 시간 외삽/구조 복원에는 실패한다.

4. **oracle library 결과가 좋다는 것은 병목이 계수 fitting이 아니라 후보 구조 탐색임을 보여준다.**
   정답에 가까운 term library가 주어지면 q NMSE가 3.7e-05까지 내려간다. 따라서 앞으로 중요한 것은 좋은 symbolic candidate를 생성하고 고르는 것이다.

5. **wave case가 더 어렵다.**
   `generic_library_ridge` full q NMSE는 heat 2.43, wave 9.89이고, `smoothed_finite_difference`도 heat 0.092, wave 3.33이다. wave는 $u_{tt}$ 추정이 필요해서 수치미분/스무딩에 더 민감하다.

## 한계와 약한 점

### 1. 아직 LLM-guided symbolic discovery의 최종 성능은 아니다

이번 결과는 외부 LLM/API를 실행하지 않은 local baseline 결과다. 따라서 “LLM이 $f(t,x)$ 수식을 잘 찾았다”는 결론은 아직 말할 수 없다. 현재까지 확실히 말할 수 있는 것은 benchmark와 평가 파이프라인, non-oracle baseline, oracle upper-bound가 구축되었다는 점이다.

### 2. 가장 좋은 non-oracle 결과가 symbolic하지 않다

`raw_finite_difference`는 성능은 좋지만 수식이 아니라 grid field를 출력한다. 논문 목표가 interpretable symbolic source recovery라면, 이 결과는 강한 diagnostic baseline이지 최종 방법은 아니다.

### 3. generic library는 OOD 일반화가 매우 약하다

`generic_library_ridge`는 train에서 잘 맞지만 OOD에서 평균 q NMSE 18.86, 최악 case 209.35까지 간다. 평균 선택 term 수도 11.81개로 많아 true source의 2--5개 term보다 복잡하다. 즉 sparse하고 해석 가능한 식을 안정적으로 찾지 못한다.

### 4. smoothing baseline이 기대와 달리 약하다

스무딩 후 미분은 noise에는 도움될 수 있지만, 현재 clean synthetic grid에서는 source의 고주파/국소 구조를 지워 성능을 떨어뜨린다. 특히 wave에서는 두 번 시간미분이 들어가 smoothing distortion이 크게 작용한다.

### 5. benchmark가 아직 synthetic 1D heat/wave에 한정된다

현재 suite는 1D, zero Dirichlet, 제한된 source family, controlled synthetic data다. 실제 실험 데이터의 measurement noise, sparse sensors, unknown boundary condition, unknown coefficients, irregular grid는 아직 다루지 않았다.

### 6. forward-solver 기반 최종 검증이 아직 중심 결과가 아니다

현재 주요 표는 source q/f NMSE 중심이다. 복원된 symbolic $f(t,x)$를 PDE solver에 넣었을 때 $u(t,x)$가 얼마나 재현되는지, 특히 OOD rollout에서 얼마나 안정적인지는 별도 주요 결과로 더 강화해야 한다.

## 현재 결과로 주장 가능한 결론

- strict heat+wave 100-case benchmark와 leakage-safe 평가 protocol을 구축했다.
- clean dense observation에서는 raw finite difference가 source field 복원에 매우 강한 baseline임을 확인했다.
- generic symbolic library fitting은 train error만으로는 부족하고 OOD/source-structure recovery에서 취약하다.
- oracle library가 거의 완벽한 성능을 보이므로, 앞으로의 핵심은 **정답에 가까운 symbolic 후보 구조를 어떻게 생성하고 선택할 것인가**이다.

## 다음 단계

1. LLM-guided candidate generation을 실제로 실행하고 `generic_library_ridge`와 비교한다.
2. 후보 선택 기준에 train residual뿐 아니라 test-id/OOD, complexity penalty, forward-solver error를 넣는다.
3. symbolic expression match 또는 support recovery metric을 추가한다.
4. noisy/sparse observation 조건을 추가해 raw finite difference baseline의 한계를 드러낸다.
5. wave case 전용 derivative/weak-form/forward fitting 전략을 따로 설계한다.
