# 2-6 — Fourier-only LLM SR loop (항≤8, x0·상수 금지)

## 가설
1차/2-1의 f 모드 복원 실패는 LLM이 비-Fourier 항(x0 선형·상수)을 제안하고 항 캡(5)<정답 8모드였기 때문.
**Fourier 모드만(np.sin/np.cos(kπx0))** 강제하고 **항을 8개까지** 허용하면 LLM이 올바른 모드 구조에 도달하고,
복원 f를 8 모드에 투영(lstsq)하면 진짜 계수를 기준선보다 훨씬 잘 복원한다.

## 방법 (in-process 몽키패치, 공유코드 미수정)
- `.env`의 `KEY` → `os.environ['OPENROUTER_API_KEY']` 매핑(evolution/main import 전).
- `utils.validate_terms` → **Fourier-only**로 교체: 항 >8 거부, `np.sin/np.cos(k*np.pi*x0)` (k 양의 정수) 패턴이
  아닌 항이 하나라도 있으면 거부. 중복 모드도 거부. 경계상수 자동 항 `["1"]`은 통과. `(is_valid, msg)` 시그니처 유지.
  - `evolution.parse_candidates`가 호출 시점에 `from utils import validate_terms` 하므로, 실행 전에
    `utils.validate_terms`를 패치하면 적용됨(확인됨).
- `prompt.make_sampler_ODE_prompt` / `data_loader.create_describe` 텍스트 교체: "오직 np.sin(kπx0)/np.cos(kπx0),
  최대 8개, x0/다항/상수 금지". evolution·main에 이미 import된 참조도 함께 패치.
- `main.main(problem_name='ID_01', evolution_num=8, max_params=12, num_equations=3, dim=2)` 실행.
- 종료 후 최신 `logs/ID_01/.../report/final_report.json`에서 best `x0_t` 코드+params를 읽어 OOD xs(101점)에서 f 평가,
  8 Fourier 모드에 lstsq 투영 → 8 계수. g는 best `x1_t` params[0]. NMSE는 `eval_report.compute_ood_nmse`.

실행 로그: `logs/ID_01/google_gemini-2.5-flash-lite/desc_de_20260602_182542/`
복원 f (8항, 모두 순수 Fourier — 정크 항 0개):
`f = 0.458·sin(πx) + 1.170·cos(πx) + 1.574·sin(2πx) − 0.572·cos(2πx) − 0.487·sin(3πx) + 2.658·cos(3πx) − 1.183·sin(4πx) − 0.515·cos(4πx)`

## 복원 계수 vs 정답
| 모드 | 복원 | 정답(GT) | 오차 |
|---|---|---|---|
| sin(πx)  | 0.4580 | 0.6  | −0.142 |
| cos(πx)  | 1.1696 | 1.4  | −0.230 |
| sin(2πx) | 1.5740 | 1.4  | +0.174 |
| cos(2πx) | −0.5722 | −0.2 | −0.372 |
| sin(3πx) | −0.4873 | −0.9 | +0.413 |
| cos(3πx) | 2.6580 | 2.5  | +0.158 |
| sin(4πx) | −1.1826 | −1.2 | +0.017 |
| cos(4πx) | −0.5148 | −0.7 | +0.185 |

- **coeff_rms = 0.2429** (정답 8계수 대비 RMS)
- **g = 1.39075** (정답 1.43526, 약 −3.1%)
- **nmse_ood = 8.63e-5**, **nmse_final_t = 8.38e-5**

## 1차/2-1 대비
| 지표 | 1차/2-1 (기본, 항≤5) | 2-6 (Fourier-only, 항≤8) |
|---|---|---|
| f 항 구조 | sin(πx),cos(πx),cos(2πx),**x0**,**상수** (정크 2항) | **sin/cos k=1..4 8모드 전부**, 정크 0항 |
| coeff_rms (8모드 투영) | **2.79** | **0.243** (약 11.5배↓) |
| g | 1.3908 | 1.3908 (동일, 상수라 1회차 고정) |
| nmse_ood | 1.52e-4 | **8.63e-5** (약 1.8배↓) |
| nmse_final_t | 1.68e-4 | **8.38e-5** (약 2.0배↓) |

(기준선 coeff_rms는 1차 보고된 5항 f를 동일 8 Fourier 기저에 lstsq 투영해 계산. 비-Fourier 항이
저주파 모드로 새어 cos(πx)≈5.3, sin(2πx)≈−3.8 등 거대한 가짜 계수를 만듦 → RMS 2.79.)

## 결론
**Fourier-only 제약은 1차/2-1보다 진짜 모드를 훨씬 잘 복원한다.** LLM이 정크(x0·상수) 없이 정확히
8개 Fourier 모드를 제안했고, 모드 구조가 정답과 일치한다. 계수 복원 오차(coeff_rms)는 2.79 → 0.243로
약 11.5배 줄었고, OOD NMSE도 1.5e-4 → 8.6e-5로 개선됐다.

남은 오차의 원인은 **데이터 노이즈 바닥**(raw 3자리 유효숫자)과 **g 오차(−3%)**다. 올바른 기저를 써도 계수가
정답에 완전히 붙지 않는 것은 1차 교훈(노이즈 바닥)과 일치한다. 더 줄이려면 2-2(약형)/2-4(평활화)/2-5(고정밀
재생성)처럼 노이즈·미분 잡음을 직접 겨냥하거나, g를 joint로 더 정확히 맞추는 것이 필요하다.
