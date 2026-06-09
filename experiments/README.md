# Experiments index

This directory contains legacy experiments and newer named experiment packages.

## Current experiment status

| folder / link | status | meaning |
|---|---|---|
| `strict_v2_llm_method_validation/` | current | strict_v2 heat/wave Gemini Flash Lite method-validation. Clean evidence is the 8-problem base pilot; `shape_v2` outputs are leaky/oracle-guided ablations only. |
| `strict_v2_llm_method_validation_report.md` | current link | symlink to `strict_v2_llm_method_validation/RESULT_REPORT.md` |
| `weak_form_300_two_models/` | legacy/current-ish | older weak-form two-model wave benchmark experiment outputs and recovery analysis |
| `4/open_llm_sweep/` | legacy | historical ID_02 OpenRouter LLM sweep |
| `2/` | legacy | numbered historical experiment group |

## Naming convention from now on

Use lowercase snake_case names that describe the experiment purpose:

```text
<dataset_or_scope>_<method_or_model>_<purpose>/
```

Examples:

- `strict_v2_llm_method_validation/`
- `strict_v2_gemini_iterative_sr_failure_cases/`
- `weak_form_300_two_models/`

Every new experiment folder should contain at least:

```text
README.md
RESULT_REPORT.md       # after a completed run
outputs/               # local run artifacts, ignored by git by default
```

## Reporting rule

Separate clean benchmark evidence from prior-informed ablations:

- **Clean**: prompt and candidate generation do not reveal benchmark-specific generator families, center lists, or hidden construction priors.
- **Leaky / oracle-guided ablation**: useful for debugging or upper-bound checks, but must not be reported as blind discovery performance.

## Rename policy

Do not rename legacy numbered folders without first updating all scripts, cached paths, and reports that reference them. New work should use descriptive snake_case folders instead of numbered directories.
