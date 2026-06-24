# Experiment 4: Lightweight LLM sweep

Runs the Fourier-only constrained SR loop for `ID_02` across multiple OpenRouter model IDs. Each model's final `f,g` is evaluated by numerically solving the wave PDE and comparing against `data/2D/ID_02.csv` and `data/2D/ID_02_ood.csv` with dataset NMSE.

## Lightweight comparison models

- `openai/gpt-4o-mini` — OpenAI lightweight baseline; not open-source, included because requested.
- `deepseek/deepseek-v4-flash` — DeepSeek lightweight/flash family.
- `z-ai/glm-4.7-flash` — GLM lightweight/flash family.
- `qwen/qwen3-8b` — small open-weight Qwen baseline.
- `meta-llama/llama-3.1-8b-instruct` — small open-weight Llama baseline.

Excluded from this pass as too heavy: 32B/70B-class models.

## Run

```bash
conda run -n pdesr python experiments/05_legacy/id_02_open_llm_sweep/run.py --problem ID_02 --evolution-num 50
```

Override models:

```bash
conda run -n pdesr python experiments/05_legacy/id_02_open_llm_sweep/run.py --problem ID_02 \
  --models openai/gpt-4o-mini deepseek/deepseek-v4-flash z-ai/glm-4.7-flash
```

## Latest artifacts

- JSON summary: `experiments/05_legacy/id_02_open_llm_sweep/summary_ID_02.json`
- CSV summary: `experiments/05_legacy/id_02_open_llm_sweep/summary_ID_02.csv`
- Per-model JSON: `experiments/05_legacy/id_02_open_llm_sweep/result_ID_02_<safe_model_name>.json`
