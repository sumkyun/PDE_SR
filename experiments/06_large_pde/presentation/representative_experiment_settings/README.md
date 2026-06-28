# 대표 실험 세팅 발표 자료

이 폴더는 `06_large_pde` 대표 실험 정리를 PPT처럼 볼 수 있도록 만든 Beamer TeX 자료다.

## 파일

- `main.tex` — 한국어 발표 슬라이드 원본
- `figures/*.png` — 정답 u, LLM 식 forward-solve u, LLM f/g, residual을 담은 2x3 결과 그림 7개
- `summary_snapshot.json` — 발표 작성 시점의 대표 케이스 요약 스냅샷
- `build.sh` — PDF 빌드 스크립트

## 빌드

```bash
cd experiments/06_large_pde/presentation/representative_experiment_settings
./build.sh
```

LaTeX 환경에 `beamer`, `kotex`, `xelatex` 또는 `lualatex`가 필요하다.
