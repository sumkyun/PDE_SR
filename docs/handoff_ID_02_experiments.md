# ID_02 실험 인수인계

## 환경

- conda 환경: `pdesr`
- Python: `3.10.20`
- 설치/확인 명령:

```bash
/home/sum/miniconda3/bin/conda run -n pdesr python -m pip install -r requirements.txt
/home/sum/miniconda3/bin/conda run -n pdesr python -c "import numpy,pandas,scipy,pde,langchain_core,langgraph,langchain_openai,pydantic,dotenv"
```

현재 위 import 검증은 통과했다.

## CSV 표준 양식

`data/2D/<problem>.csv`, `data/2D/<problem>_ood.csv`는 모두 아래 형식이어야 한다.

```csv
t/x,0.0000,0.0100,...,1.0000
0.0000,<u(t0,x0)>,<u(t0,x1)>,...
0.0100,<u(t1,x0)>,<u(t1,x1)>,...
```

처리 완료:

- `data/2D/ID_02.csv`
- `data/2D/ID_02_ood.csv`

둘 다 `ID_01`과 같은 `t/x` 헤더 + 첫 열 시간 라벨 형식으로 정규화했다.

## ID_02 방정식

`data/json/ID_02.json`은 heat가 아니라 wave다.

```text
u_tt = 0.02*u_xx - 0.03*u + 0.04*f(x)
```

따라서 forcing residual은 heat의 `u_t`가 아니라 `u_tt`로 계산해야 한다. 이 반영은 완료했다.

## 전처리

```bash
/home/sum/miniconda3/bin/conda run -n pdesr python preprocess_pde.py --problem ID_02
```

검증된 생성물:

- `data/sr/ID_02/ID_02_train.csv`
- `data/sr/ID_02/ID_02_test_id.csv`
- `data/sr/ID_02/ID_02_test_ood.csv`
- `data/sr/ID_02/ID_02_boundary.json`

최근 검증 결과:

- 각 SR CSV rows: `99`
- 컬럼: `t, x0, x1, x0_t, x1_t`
- 비수치/NaN 없음
- boundary JSON에 `equation_kind=wave`, `time_derivative=u_tt` 기록됨

## 실험 스크립트 실행법

기본값은 현재 대상인 `ID_02`다. 다른 CSV/JSON으로 바꾸려면 문제명만 바꾼다.

```bash
cd /home/sum/Document/PDESR
/home/sum/miniconda3/bin/conda run -n pdesr python experiments/05_legacy/id_02_method_comparison/2-1_fourier_baseline/run.py --problem ID_02
/home/sum/miniconda3/bin/conda run -n pdesr python experiments/05_legacy/id_02_method_comparison/2-2_weakform/run.py --problem ID_02
/home/sum/miniconda3/bin/conda run -n pdesr python experiments/05_legacy/id_02_method_comparison/2-3_spectral/run.py --problem ID_02
/home/sum/miniconda3/bin/conda run -n pdesr python experiments/05_legacy/id_02_method_comparison/2-4_smoothing/run.py --problem ID_02
```

공통 유틸:

- `experiments/05_legacy/id_02_method_comparison/experiment_utils.py`

여기서 문제명 인자, JSON 메타데이터, PDE 계수, GT Fourier coefficient, forcing 복원, heat-only OOD NMSE skip을 공통 처리한다.

## 최근 ID_02 스모크 결과

- `2-1_fourier_baseline`: 실행 성공, `coeff_rms=0.125633`
- `2-2_weakform`: 실행 성공, `coeff_rms=0.878792`
- `2-3_spectral`: 실행 성공, `coeff_rms=1.090846`
- `2-4_smoothing`: 실행 성공, `coeff_rms=0.096237`
- `2-6_fourier_llm`: 실제 OpenRouter/API 호출 포함 실행 성공, `ran_ok=true`, `coeff_rms=0.125633`, 로그 `logs/ID_02/google_gemini-2.5-flash-lite/desc_de_20260604_121304/`

`2-4_smoothing`이 현재 ID_02 residual recovery 기준으로 가장 좋다. LLM constrained loop인 `2-6`은 Fourier 8개 항 구조를 정상 생성했고, 결과는 `2-1`과 같은 residual 계수 수준이다.

## 제한사항

- `eval_report.compute_ood_nmse`와 `pde_solver.ForwardFitter`는 heat/diffusion forward solver다.
- ID_02는 wave라서 OOD forward NMSE는 현재 `None`으로 skip된다. residual/Fourier coefficient recovery 실험은 정상 작동한다.
- `2-5_highprecision`은 heat/diffusion py-pde 재생성 self-consistency 전용이다. ID_02 wave 재생성 실험으로 쓰면 안 된다.
- `2-6_fourier_llm`은 `--problem` 기반이며, ID_02에 대해 OpenRouter/API 실제 호출까지 완료했다. 재실행 시 API 비용/시간이 발생한다.

## 주요 수정 파일

- `data/2D/ID_02.csv`
- `data/2D/ID_02_ood.csv`
- `preprocess_pde.py`
- `data_loader.py`
- `utils.py`
- `main.py`
- `evolution.py`
- `pde_solver.py`
- `experiments/05_legacy/id_02_method_comparison/experiment_utils.py`
- `experiments/05_legacy/id_02_method_comparison/2-1_fourier_baseline/run.py`
- `experiments/05_legacy/id_02_method_comparison/2-2_weakform/run.py`
- `experiments/05_legacy/id_02_method_comparison/2-3_spectral/run.py`
- `experiments/05_legacy/id_02_method_comparison/2-4_smoothing/run.py`
- `experiments/05_legacy/id_02_method_comparison/2-5_highprecision/run.py`
- `experiments/05_legacy/id_02_method_comparison/2-6_fourier_llm/run.py`
