# 전체 과정과 루프

이 프로젝트는 한 번의 전처리 뒤, **SR 루프를 `evolution_num` 번 반복**하며 $f$·$g$ 를
개선한다. 기본 반복 수는 **20회**.

---

## 전체 과정 (end-to-end)

```
[1] 전처리 (1회)         preprocess_pde.py
      raw u(t,x)  ─▶  forcing·경계 타깃 (data/sr/ID_01/*.csv)

[2] 데이터 로드 (1회)    data_loader.load_dataframes
      train / test_id / test_ood

[3] SR 루프 (evolution_num회 = 기본 20)     main.run_evolution
      매 반복: LLM이 f 항 제안 → 계수 적합 → 채점 → 베스트 갱신
      직전 베스트를 다음 반복 프롬프트에 피드백

[4] 리포트 (1회)         io_utils.save_final_report
      logs/<problem>/.../report/final_report.txt
      (복원된 f·g 식, MSE, 반복별 기록)
```

전처리·로드·리포트는 각 1회, **가운데 SR 루프만 반복**된다.

---

## 한 번의 반복 (iteration) 내부

LangGraph로 7개 노드가 순서대로 돈다 (`evolution.link_nodes`):

```
START
  └▶ make_func_list      직전 베스트 코드를 함수로 컴파일
  └▶ make_prompt         describe + [Previous Attempt](직전 f·g 계수·MSE) → 프롬프트
  └▶ sampler             LLM 1회 호출 → f 후보 num_equations개(기본 3)
  └▶ parse_candidates    각 후보의 f 항 → 함수 코드 (g는 상수 자동)
  └▶ evaluate_candidates 각 후보를 DE/BFGS로 계수 적합 → MSE (병렬)
  └▶ select_best         f·g 각각 최저 MSE 식을 합성 베스트로
  └▶ update_global_best  전역 베스트 갱신(단조 개선)
END
```

- 한 반복 = **LLM 1회 호출** + 후보 **3개** 최적화.
- 에러가 나면 그 노드에서 `make_func_list` 로 되돌아가 재시작한다(같은 반복 안에서,
  LangGraph `recursion_limit`=15 까지). 한도를 넘으면 그 반복은 건너뛰고 다음으로 간다.

---

## 반복 간 연결 (피드백 루프)

각 반복의 베스트가 **다음 반복의 입력**으로 들어간다 — 프롬프트의 `[Previous Attempt]`
블록에 직전 $f$ 의 항·계수와 $g$ 값, 그리고 MSE가 실린다. LLM은 그걸 보고 **중복을 피하고
구조를 바꿔** 더 나은 $f$ 를 제안한다. 전역 베스트는 단조적으로만 갱신되므로 점수가
나빠지지 않는다.

```
반복 t        반복 t+1            반복 t+2
 best_t  ──▶  [Previous Attempt]  ──▶  ...
              + 새 제안 → best_{t+1}
```

---

## 루프 횟수와 종료

- **반복 수 = `--evolution_num` (기본 20).** 고정 횟수만큼 돌고 멈춘다(수렴 조기종료 없음).
- 멈춘 뒤 전역 베스트를 `final_report.txt` 에 기록.

| 값 | 기본 | 의미 |
|---|---|---|
| `evolution_num` | **20** | 바깥 루프 반복 수 (= LLM 호출 수) |
| `num_equations` | 3 | 반복당 LLM이 내는 f 후보 수 |
| 후보 평가 총수 | 20 × 3 = **60** | 전체에서 적합·채점되는 f 후보 수 |
| `recursion_limit` | 15 | 한 반복 내 에러 재시작 한도 |
| `max_params` | 10 | 계수 배열 초기 크기 |

예: `python main.py --problem_name ID_01 --evolution_num 20`
→ LLM 20회 호출, f 후보 60개 평가, 최종 베스트 $f$·$g$ 리포트.

---

## 리포트 (출력물)

결과는 `logs/<problem>/<model>/<run>/` 아래에 저장된다:

```
run.log                         실행 로그
report/final_report.txt         사람용 최종 요약
report/final_report.json        기계용 최종 결과
report/generated_equations.json 반복별 모든 후보 식·점수
iteration_json/<problem>_<i>.json  반복 i의 상세 상태
```

(아래에서 차원 `x0_t` = forcing $f$, `x1_t` = 경계상수 $g$ 로 읽으면 된다.)

### `final_report.txt` (사람용)
- **[Experiment Configuration]** — 총 소요시간, 에러 수, 설정값(problem, dim,
  max_params, evolution_num, num_equations, 모델명, DE/BFGS tolerance 등).
- **[Execution Environment]** — CPU/메모리/Python/NumPy 등 실행 환경.
- **[Runtime Metrics]** — 반복 수, 총·평균 wall/CPU 시간, 단계(노드)별 시간 요약.
- **[Best ODE System Pair]** — 베스트가 나온 반복 번호, 그리고 차원별로:
  - `Score (MSE)` : 그 식의 train MSE
  - `Parameters`  : 최적화된 계수
  - `Code`        : 생성된 함수 코드
  - `Equation`    : 읽기 쉬운 식 (예: `f = 0.55*np.sin(np.pi*x0) + ...`)

### `final_report.json` (기계용)
키: `problem_name`, `evolution_num`, `total_duration`, `total_error_count`, `config`,
`best_scores_per_dim`(차원별 MSE), `best_iteration_per_dim`(차원별 베스트가 나온 반복),
`best_code_per_dim`, `best_params_per_dim`, `best_iteration`, `runtime_metrics_summary`,
`resource_usage`.

### `generated_equations.json` (반복별 전체 기록)
- `iterations[]` : 각 반복마다 `num_candidates`, `best_candidate_scores`, 그리고
  `candidates[]`(후보별 `equations`(코드)·`dim_scores`(MSE)·`params`·
  `optimization_methods`·`reasoning`), 런타임 메트릭.
- `global_best` : 그 시점까지의 전역 베스트(`equations`·`dim_scores`·`params`).

### `iteration_json/<problem>_<i>.json` (반복 i 스냅샷)
그 반복의 상태: `generated_code`, `score`(train/test_id/**test_ood** MSE),
`best_ode_system`, `current_ode_system`, `evaluated_candidates`, `token_usage`,
런타임 메트릭 등.

### OOD NMSE & 최종시점(t=10) 정확도  ※리포트에 추가할 지표

**SR 루프가 끝나면 최종 $f(x)$·$g$ 를 얻는다.** 이 완성된 $f$·$g$ 를 **수치해석으로
정방향으로 풀어** OOD 데이터를 얼마나 재현하는지 NMSE로 적는다(단순 타깃 MSE가 아님).

**수치해석은 데이터를 만든 방식과 똑같이** 한다 — `gen_data/test_06_01_heat_1D_backup.py`
와 동일한 **`py-pde`** 설정을 쓴다(솔버 불일치로 인한 오차 방지):

```python
import pde
from pde import CartesianGrid, ScalarField, PDE, MemoryStorage

grid  = CartesianGrid([[0, 1.0]], [101])          # 데이터와 동일 격자
ff    = ScalarField(grid, data=f_final)           # SR로 복원한 forcing f(x)
ic    = ScalarField(grid, data=u_obs_ood[0])      # OOD 초기조건 u(t=0, x)

# u_t = 0.01*laplace(u) + 0.03*u + 0.02*ff   (alpha,beta,gamma 동일)
# Robin "mixed": du/dn + value*u = const  ->  복원한 g 를 const 로
eq = PDE(
    {"u": "0.01*laplace(u) + 0.03*u + 0.02*ff"},
    bc={"x-": {"type": "mixed", "value": -1, "const": -g_final},
        "x+": {"type": "mixed", "value":  1, "const":  g_final}},
    consts={"ff": ff},
)
storage = MemoryStorage()
eq.solve(ic, t_range=10.0, dt=1e-4, tracker=storage.tracker(0.01))  # OOD: t_end=10
u_pred = np.array(storage.data)                    # (n_t, Nx)
```

이렇게 얻은 $u_{\text{pred}}$ 를 관측 OOD $u_{\text{obs}}$ 와 비교해 두 값을 **따로** 적는다:

- **OOD NMSE** (전체 격자, $t\in[0,10]$):

$$\mathrm{NMSE}_{\text{ood}} = \frac{\sum_{i,j}\bigl(u_{\text{pred}}(t_i,x_j)-u_{\text{obs}}(t_i,x_j)\bigr)^2}{\sum_{i,j} u_{\text{obs}}(t_i,x_j)^2}$$

- **최종시점 정확도** ($t=10$ 공간 프로파일만):

$$\mathrm{NMSE}_{t=10} = \frac{\sum_j\bigl(u_{\text{pred}}(10,x_j)-u_{\text{obs}}(10,x_j)\bigr)^2}{\sum_j u_{\text{obs}}(10,x_j)^2}$$

NMSE는 관측 크기로 정규화돼 스케일 무관, **0에 가까울수록** 좋다.

> 참고: 데이터 생성 BC는 `mixed`(Robin)으로 `value=∓1, const=∓g`(왼쪽 −, 오른쪽 +)이며,
> $s\,u_x+\lambda u=g$ ($s=\lambda=1$, $g=1.43526$)와 같다. 같은 규약을 그대로 쓴다.
> 현재 `score.test_ood` 는 **forcing 타깃** MSE라, 위의 **해 $u$** 기반 NMSE 두 개는 SR 종료
> 후 별도로 계산해 리포트에 추가한다.

---

관련 문서: 입출력은 `llm_io.md`, 채점·선택은 `evaluation.md`, 문제 정의는
`README_research.md`.
