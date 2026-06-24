# Weak-form 300 WBENCH two-model run plan

Worker: `worker-1`  
Task: map the existing weak-form/open-LLM pipeline and produce an exact run plan for 300 WBENCH wave benchmarks with Gemini Flash Lite and GPT.  
Target output root for this team run: `experiments/04_weak_form_300_two_models/`.

## Scope and constraints

- Target repository: `/home/sum/Document/PDESR`.
- `/home/sum/Document/PDESR/AGENTS.md` is absent; the active launcher/team guidance says to preserve the existing data layout and write experiment outputs only under `experiments/04_weak_form_300_two_models` unless assigned otherwise.
- Do not rewrite `data/` or the existing `experiments/2` / `experiments/4` result files for the full run.
- Do not expose `.env` values. The repository currently has `.env` key name `KEY`; core `evolution.py` reads `OPENROUTER_API_KEY` at import time.

## Existing data inventory

Verified locally on 2026-06-04:

- `data/benchmarks/wave/accepted.csv`: 300 accepted WBENCH rows.
- `data/benchmarks/wave/manifest.csv`: 300 rows with `problem`, `id_csv`, `ood_csv`, `metadata_json`, `sr_dir`, recovery diagnostics.
- `data/benchmarks/wave/splits.csv`: 600 rows (`id` and `ood` per problem).
- `data/benchmarks/wave/summary.json`: `accepted_count=300`, `split_rows=600`, `wave_pde_verified=true`, no missing rows.
- `data/json/WBENCH_*.json`: 300 metadata files.
- `data/2D/WBENCH_*.csv`: 600 compatibility raw-grid CSVs including `_ood` files.
- `data/sr/WBENCH_*`: 300 SR-ready directories; no missing `train`, `test_id`, `test_ood`, or `boundary.json` files in local verification.

Canonical problem sequence:

```bash
cd /home/sum/Document/PDESR
python3 - <<'PY'
import csv
from pathlib import Path
with Path('data/benchmarks/wave/accepted.csv').open(newline='') as f:
    problems = [row['problem'] for row in csv.DictReader(f)]
print(len(problems))
print('\n'.join(problems[:6]))
print('...')
print('\n'.join(problems[-6:]))
PY
```

Expected first/last from the current corpus:

- First six: `WBENCH_001_GM2P00`, `WBENCH_001_GP0P00`, `WBENCH_001_GP2P00`, `WBENCH_002_GM2P00`, `WBENCH_002_GP0P00`, `WBENCH_002_GP2P00`.
- Last six: `WBENCH_099_GM2P00`, `WBENCH_099_GP0P00`, `WBENCH_099_GP2P00`, `WBENCH_100_GM2P00`, `WBENCH_100_GP0P00`, `WBENCH_100_GP2P00`.

## Existing pipeline map

### 1. Raw-grid to SR preprocessing

- Entry point: `preprocess_pde.py --problem <problem>`.
- Reads:
  - `data/json/<problem>.json`
  - `data/2D/<problem>.csv`
  - `data/2D/<problem>_ood.csv`
- Writes:
  - `data/sr/<problem>/<problem>_train.csv`
  - `data/sr/<problem>/<problem>_test_id.csv`
  - `data/sr/<problem>/<problem>_test_ood.csv`
  - `data/sr/<problem>/<problem>_boundary.json`
- Important behavior: detects wave problems via metadata and uses `u_tt` for forcing recovery.
- Current status: all 300 WBENCH SR directories are already present, so this is a validation/rebuild fallback, not a required full-run step.

### 2. Weak-form numeric baseline

- Entry point: `experiments/05_legacy/id_02_method_comparison/2-2_weakform/run.py --problem <problem>`.
- Core function: `recover_coeffs(ts, xs, U, params)`.
- Uses `experiments/05_legacy/id_02_method_comparison/experiment_utils.py` for metadata, Fourier basis, PDE params, ground-truth Fourier projection, and OOD scoring helper.
- Current output behavior: writes `experiments/05_legacy/id_02_method_comparison/2-2_weakform/result_<problem>.json`.
- Full-run risk: current output path is outside `experiments/04_weak_form_300_two_models`; do not use it directly for the team full run unless output redirection/copying is added in an output-owned wrapper.
- Scientific caveat: the current weak-form baseline uses Fourier modes `k=1..4`, so it is a fixed-basis projection baseline. It will not exactly represent all WBENCH forcing families (e.g. Gaussian/rational/mixed/localized forcing).

### 3. General LLM symbolic-regression loop

- Entry point: `main.py`.
- CLI of interest:
  - `--problem_name <problem>`
  - `--sampler_model_name <openrouter-model-id>`
  - `--evolution_num <n>`
  - `--num_equations <n>`
  - `--max_params <n>`
  - `--timeout <seconds>`
  - `--max_retries <n>`
  - `--eval_mode residual|forward`
- Internal loop: `evolution.py` uses `ChatOpenAI(..., base_url=https://openrouter.ai/api/v1)` and prompts only for `f`; boundary `g` is auto-filled as constant term `x1_t = params[0]`.
- Current report output:
  - `logs/<problem>/<safe_model>/desc_de_<timestamp>/run.log`
  - `logs/<problem>/<safe_model>/desc_de_<timestamp>/iteration_json/*.json`
  - `logs/<problem>/<safe_model>/desc_de_<timestamp>/report/generated_equations.json`
  - `logs/<problem>/<safe_model>/desc_de_<timestamp>/report/final_report.json`
  - `logs/<problem>/<safe_model>/desc_de_<timestamp>/report/final_report.txt`
- Full-run risk: direct `main.py` writes under `logs/`, outside the assigned experiment output root. A wrapper should copy or summarize required report artifacts under `experiments/04_weak_form_300_two_models` and leave `logs/` as implementation logs only if the leader accepts that existing pipeline behavior.

### 4. OpenRouter/Fourier robust wrapper

- Entry point: `experiments/05_legacy/id_02_open_llm_sweep/run.py`.
- CLI of interest:
  - `--problem <problem>`
  - `--models <model...>`
  - `--evolution-num <n>`
  - `--num-equations <n>`
  - `--max-params <n>`
  - `--timeout <seconds>`
  - `--max-retries <n>`
- Adds useful robust behavior:
  - Maps `.env` `KEY` to `OPENROUTER_API_KEY` before importing/running the LLM loop.
  - Patches prompt/validator to Fourier-only terms up to 8 terms.
  - Coerces raw JSON model responses when provider structured-output parsing is brittle.
  - Evaluates final `f,g` on ID and OOD raw grids via `eval_report.compute_ood_nmse`.
- Current output behavior:
  - Per-model JSON: `experiments/05_legacy/id_02_open_llm_sweep/result_<problem>_<safe_model>.json`.
  - Per-problem summary: `experiments/05_legacy/id_02_open_llm_sweep/summary_<problem>.json`.
- Full-run risk: output path collides in `experiments/05_legacy/id_02_open_llm_sweep`; use its logic but write to `experiments/04_weak_form_300_two_models` for this team run.

### 5. OOD evaluation

- Entry point: `eval_report.compute_ood_nmse(f_values, g, raw_ood, pde_params)`.
- Wave support: implemented in `eval_report.solve_wave_1d` / `compute_wave_ood_nmse`.
- Inputs:
  - `f_values`: recovered forcing sampled on the raw-grid `xs`.
  - `g`: scalar Robin boundary constant.
  - `raw_ood`: tuple `(ts, xs, U)` from `data_loader.load_raw_grids(problem)['ood']`.
  - `pde_params`: from metadata; for wave include `equation_kind='wave'`, `alpha`, `beta`, `gamma`, Robin terms, `dt`, and initial velocity.
- Output metrics:
  - `nmse_ood`: whole-grid normalized MSE.
  - `nmse_final_t`: normalized MSE at final OOD time.

## Exact model IDs for this run

Use OpenRouter model IDs because the repository pipeline is OpenRouter-based.

- Gemini Flash Lite lane: `google/gemini-2.5-flash-lite` (already the default in `main.py`).
- GPT lane: `openai/gpt-4o-mini` (existing supported GPT-family lightweight lane in `experiments/05_legacy/id_02_open_llm_sweep`; prior artifacts also show `openai/gpt-4.1-nano`, but this plan chooses one exact GPT lane to remove ambiguity).

If the leader specifically wants a different GPT model, substitute it consistently in the `MODELS` array and output filenames before starting the full run.

## Preflight commands

Run from repository root:

```bash
cd /home/sum/Document/PDESR
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

/home/sum/miniconda3/envs/pdesr/bin/python -c \
  "import numpy,pandas,scipy,pde,langchain_core,langgraph,langchain_openai,pydantic,dotenv; print('imports_ok')"

# Do not print secrets. Map KEY -> OPENROUTER_API_KEY before importing evolution.py/main.py.
set -a
source .env
set +a
export OPENROUTER_API_KEY="${OPENROUTER_API_KEY:-${KEY:?KEY or OPENROUTER_API_KEY required}}"

# Verify corpus completeness without writing data.
/home/sum/miniconda3/envs/pdesr/bin/python - <<'PY'
import csv
from pathlib import Path
rows = list(csv.DictReader(Path('data/benchmarks/wave/accepted.csv').open(newline='')))
assert len(rows) == 300, len(rows)
missing = []
for row in rows:
    p = row['problem']
    req = [
        Path('data/json') / f'{p}.json',
        Path('data/2D') / f'{p}.csv',
        Path('data/2D') / f'{p}_ood.csv',
        Path('data/sr') / p / f'{p}_train.csv',
        Path('data/sr') / p / f'{p}_test_id.csv',
        Path('data/sr') / p / f'{p}_test_ood.csv',
        Path('data/sr') / p / f'{p}_boundary.json',
    ]
    missing.extend(str(x) for x in req if not x.exists())
assert not missing, missing[:10]
print('corpus_ok', len(rows))
PY
```


## Actual Task-2 runner discovered during validation

A task-2 runner now exists at `experiments/04_weak_form_300_two_models/run.py`. Its actual CLI differs from the initial wrapper contract above and should be treated as the current implementation source of truth unless worker-2/leader changes it:

```bash
/home/sum/miniconda3/envs/pdesr/bin/python \
  experiments/04_weak_form_300_two_models/run.py \
  --models google/gemini-2.5-flash-lite openai/gpt-4o-mini \
  --limit 3 \
  --timeout 120
```

Full run with the actual CLI:

```bash
/home/sum/miniconda3/envs/pdesr/bin/python \
  experiments/04_weak_form_300_two_models/run.py \
  --models google/gemini-2.5-flash-lite openai/gpt-4o-mini \
  --batch-size 8 \
  --top-k 24 \
  --timeout 240 \
  --force-llm
```

Actual runner behavior:

- Reads the canonical problem list from `data/benchmarks/wave/accepted.json`.
- Builds a weak-form dictionary from ID data, sends top ranked dictionary terms to each model, asks each model to select up to 5 term IDs, refits selected terms on ID data, and evaluates final `f,g` on ID/OOD raw grids.
- Loads the OpenRouter API key from process `OPENROUTER_API_KEY`, `.env` `OPENROUTER_API_KEY`, or `.env` `KEY`, without printing secrets.
- Writes only under `experiments/04_weak_form_300_two_models/`: `results/`, `llm_cache/`, `summary.csv`, `summary.json`, and `REPORT.md`.
- Falls back to deterministic top-5 weak-form terms if the API call fails; validate `selection_source` to distinguish true model selections from fallbacks.

## Required output-owned wrapper contract

Because the reusable scripts write outside the assigned output root, the full 300×2 run should be launched through a new output-owned wrapper under `experiments/04_weak_form_300_two_models/`.

Recommended interface:

```bash
/home/sum/miniconda3/envs/pdesr/bin/python \
  experiments/04_weak_form_300_two_models/run.py \
  --manifest data/benchmarks/wave/accepted.csv \
  --models google/gemini-2.5-flash-lite openai/gpt-4o-mini \
  --out-dir experiments/04_weak_form_300_two_models \
  --evolution-num 50 \
  --num-equations 3 \
  --max-params 12 \
  --timeout 180 \
  --max-retries 2 \
  --smoke 3
```

After the smoke passes, run the full set:

```bash
/home/sum/miniconda3/envs/pdesr/bin/python \
  experiments/04_weak_form_300_two_models/run.py \
  --manifest data/benchmarks/wave/accepted.csv \
  --models google/gemini-2.5-flash-lite openai/gpt-4o-mini \
  --out-dir experiments/04_weak_form_300_two_models \
  --evolution-num 50 \
  --num-equations 3 \
  --max-params 12 \
  --timeout 180 \
  --max-retries 2
```

Wrapper behavior to implement/validate before full run:

1. Read `problem` IDs in order from `data/benchmarks/wave/accepted.csv`.
2. Validate existing SR/raw/metadata files; do not rebuild data unless explicitly requested.
3. For each `(problem, model)`:
   - Create a unique output directory:
     - `experiments/04_weak_form_300_two_models/runs/<problem>/<safe_model>/`
   - Run the robust OpenRouter/Fourier-patched LLM path from `experiments/05_legacy/id_02_open_llm_sweep/run.py`, or reuse equivalent logic in-process.
   - Preserve/copy final report pointers and summary values into the output-owned per-run JSON.
   - Compute/report ID and OOD wave NMSE via `eval_report.compute_ood_nmse`.
   - Write a status JSON even on failure.
4. Maintain resumability:
   - Skip completed `(problem, model)` when `result.json` has `ran_ok=true`, unless `--force` is passed.
   - Keep failures as JSON with traceback/error string and enough metadata to retry.
5. Write aggregate artifacts under the assigned root:
   - `experiments/04_weak_form_300_two_models/status.csv`
   - `experiments/04_weak_form_300_two_models/status.json`
   - `experiments/04_weak_form_300_two_models/summary.csv`
   - `experiments/04_weak_form_300_two_models/summary.json`
   - `experiments/04_weak_form_300_two_models/REPORT.md`

## Minimal result schema for worker-2/worker-3 handoff

Each per-run JSON should include:

```json
{
  "problem": "WBENCH_001_GM2P00",
  "model": "google/gemini-2.5-flash-lite",
  "safe_model": "google_gemini-2.5-flash-lite",
  "ran_ok": true,
  "error": null,
  "elapsed_sec": 0.0,
  "started_at_utc": "...",
  "ended_at_utc": "...",
  "source_log_dir": "logs/<problem>/<safe_model>/desc_de_<timestamp>",
  "source_final_report": "logs/<problem>/<safe_model>/desc_de_<timestamp>/report/final_report.json",
  "f_code": "def x0_t(...): ...",
  "f_params": [],
  "g": 0.0,
  "gt_g": 0.0,
  "recovered_coeffs": [],
  "gt_coeffs": [],
  "coeff_rmse": 0.0,
  "dataset_nmse": {
    "in_dist": {"nmse_ood": 0.0, "nmse_final_t": 0.0},
    "ood": {"nmse_ood": 0.0, "nmse_final_t": 0.0}
  }
}
```

Aggregate `summary.csv` should have at least:

```text
problem,candidate_id,family,difficulty,g_gt,model,ran_ok,error,elapsed_sec,coeff_rmse,id_nmse,id_nmse_final_t,ood_nmse,ood_nmse_final_t,result_json,source_final_report
```

## Safe smoke sequence

Use the first three problems from the manifest because they cover one forcing candidate with three `g` values:

```bash
/home/sum/miniconda3/envs/pdesr/bin/python \
  experiments/04_weak_form_300_two_models/run.py \
  --manifest data/benchmarks/wave/accepted.csv \
  --models google/gemini-2.5-flash-lite openai/gpt-4o-mini \
  --out-dir experiments/04_weak_form_300_two_models \
  --evolution-num 2 \
  --num-equations 1 \
  --max-params 12 \
  --timeout 120 \
  --max-retries 1 \
  --smoke 3
```

Smoke pass criteria:

- Six per-run JSON files exist under `runs/` (3 problems × 2 models).
- Each result has either `ran_ok=true` and ID/OOD metrics, or a structured `error` with no crash of the wrapper.
- `status.csv` and `summary.json` are written under `experiments/04_weak_form_300_two_models/`.
- No files under `data/` are modified.

## Full-run sequence

After smoke pass and API/cost confirmation by the leader lane, run sequentially to avoid CPU/API oversubscription:

```bash
/home/sum/miniconda3/envs/pdesr/bin/python \
  experiments/04_weak_form_300_two_models/run.py \
  --manifest data/benchmarks/wave/accepted.csv \
  --models google/gemini-2.5-flash-lite openai/gpt-4o-mini \
  --out-dir experiments/04_weak_form_300_two_models \
  --evolution-num 50 \
  --num-equations 3 \
  --max-params 12 \
  --timeout 180 \
  --max-retries 2
```

If rate limits or credentials block full execution, run the maximal feasible smoke/partial subset and write exact blockers into:

- `experiments/04_weak_form_300_two_models/status.json`
- `experiments/04_weak_form_300_two_models/REPORT.md`

## Verification plan

Before full run:

```bash
cd /home/sum/Document/PDESR
/home/sum/miniconda3/envs/pdesr/bin/python -m py_compile \
  preprocess_pde.py main.py evolution.py eval_report.py \
  experiments/05_legacy/id_02_method_comparison/2-2_weakform/run.py \
  experiments/05_legacy/id_02_open_llm_sweep/run.py

/home/sum/miniconda3/envs/pdesr/bin/python -c \
  "import numpy,pandas,scipy,pde,langchain_core,langgraph,langchain_openai,pydantic,dotenv; print('imports_ok')"

/home/sum/miniconda3/envs/pdesr/bin/python - <<'PY'
import csv, json
from pathlib import Path
rows = list(csv.DictReader(Path('data/benchmarks/wave/accepted.csv').open(newline='')))
assert len(rows) == 300
assert json.loads(Path('data/benchmarks/wave/summary.json').read_text())['wave_pde_verified'] is True
print('manifest_ok')
PY
```

After smoke/full run:

```bash
/home/sum/miniconda3/envs/pdesr/bin/python - <<'PY'
import csv, json
from pathlib import Path
root = Path('experiments/04_weak_form_300_two_models')
rows = list(csv.DictReader((root / 'summary.csv').open(newline='')))
print('summary_rows', len(rows))
assert rows
for required in ['problem','model','ran_ok','ood_nmse','ood_nmse_final_t','result_json']:
    assert required in rows[0], required
print('summary_schema_ok')
PY
```

## Coordination and ownership notes

- Worker-2 boundary: implement/validate the model runner and API/model configuration. The critical handoff is the `.env` `KEY` → `OPENROUTER_API_KEY` mapping before `evolution.py` import and using exact model IDs `google/gemini-2.5-flash-lite` and `openai/gpt-4o-mini` unless changed by the leader.
- Worker-3 boundary: own OOD evaluator/report integration. The per-run JSON schema above gives the fields needed for aggregate reporting without requiring worker-3 to parse raw `logs/` internals.
- Shared-file risk: existing `experiments/05_legacy/id_02_open_llm_sweep/run.py` and `experiments/05_legacy/id_02_method_comparison/2-2_weakform/run.py` are useful references, but editing them is outside this task and may collide with other lanes. Prefer a new wrapper under the assigned output root.
- Data-layout risk: `data/benchmarks/wave` and `data/2D` contain accepted/generated benchmark artifacts. Do not run organizer/generation scripts during the experiment run.

## Subagent findings integrated

- Repository map probe `019e9133-92c8-7b10-8092-6c5e9000b20d` confirmed the corpus, entry points, OOD scoring path, and output-boundary risks.
- Run-plan hazard probe `019e9133-b349-7503-a391-b1a879ac9fcf` confirmed output-owned wrapper need, exact preflight/API env sequence, model ambiguity, and worker-2/worker-3 boundaries.
