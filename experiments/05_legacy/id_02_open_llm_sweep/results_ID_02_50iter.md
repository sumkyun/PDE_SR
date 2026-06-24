# Experiment 4 ID_02 lightweight LLM sweep results (50 iter)

- Problem: `ID_02`
- Evaluation: final LLM-proposed `f` is used in the numerical wave PDE solver, then compared to ID/OOD datasets with NMSE.
- Iteration budget: `50` per model
- Heavy models excluded from final pass: 32B/70B-class models.

## Current status

| Model | Status | Completed iter | Best iter | ID NMSE | OOD NMSE | OOD final-t NMSE |
|---|---:|---:|---:|---:|---:|---:|
| `openai/gpt-4o-mini` | completed | 50 | 10 | 2.765715792e-05 | 0.001514024586 | 0.03022884113 |
| `deepseek/deepseek-v4-flash` | completed | 50 | 1 | 2.765715792e-05 | 0.001514024586 | 0.03022884113 |
| `z-ai/glm-4.7-flash` | running | 33 | — | — | — | — |
| `qwen/qwen3-8b` | completed | 50 | 21 | 2.765715792e-05 | 0.001514024586 | 0.03022884113 |
| `meta-llama/llama-3.1-8b-instruct` | completed | 50 | 11 | 2.759144504e-05 | 0.001097405403 | 0.0170222029 |

## Artifact paths

- `openai/gpt-4o-mini`
  - report: `/home/sum/Document/PDESR/logs/ID_02/openai_gpt-4o-mini/desc_de_20260604_134132/report/final_report.json`
  - result: `experiments/05_legacy/id_02_open_llm_sweep/result_ID_02_openai_gpt-4o-mini.json`
- `deepseek/deepseek-v4-flash`
  - report: `/home/sum/Document/PDESR/logs/ID_02/deepseek_deepseek-v4-flash/desc_de_20260604_134758/report/final_report.json`
  - result: `experiments/05_legacy/id_02_open_llm_sweep/result_ID_02_deepseek_deepseek-v4-flash.json`
- `z-ai/glm-4.7-flash`
  - report: `/home/sum/Document/PDESR/logs/ID_02/z-ai_glm-4.7-flash/desc_de_20260604_142340/report/final_report.json`
  - result: `experiments/05_legacy/id_02_open_llm_sweep/result_ID_02_z-ai_glm-4.7-flash.json`
- `qwen/qwen3-8b`
  - report: `/home/sum/Document/PDESR/logs/ID_02/qwen_qwen3-8b/desc_de_20260604_142340/report/final_report.json`
  - result: `experiments/05_legacy/id_02_open_llm_sweep/result_ID_02_qwen_qwen3-8b.json`
- `meta-llama/llama-3.1-8b-instruct`
  - report: `/home/sum/Document/PDESR/logs/ID_02/meta-llama_llama-3.1-8b-instruct/desc_de_20260604_142340/report/final_report.json`
  - result: `experiments/05_legacy/id_02_open_llm_sweep/result_ID_02_meta-llama_llama-3.1-8b-instruct.json`

## Notes

- Models marked `running` are still executing; rerun this script after completion to refresh the table.
- Earlier 4-iteration preview results were archived under `experiments/05_legacy/id_02_open_llm_sweep/archive_iter4/`.
