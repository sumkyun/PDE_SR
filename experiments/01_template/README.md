# Experiment: <experiment_slug>

Status: draft | running | complete | archived

## Goal

What question does this experiment answer?

## Hypothesis

What do you expect to happen, and what would disconfirm it?

## Package contents

This folder is the home for this experiment. It should contain the experiment-specific code, settings, planning notes, data references, run commands, and final report needed to understand the experiment without hunting through the repository.

Large, canonical, or shared datasets are **not** copied here. Record them in `dataset_manifest.example.yaml` (or rename it to `dataset_manifest.yaml`) with paths, generation commands, versions, and checksums.

## Data

- Manifest: `dataset_manifest.example.yaml`
- Canonical/shared data root: `<data/or/external/path>`
- Generated local scratch data: keep out of git unless intentionally curated.

## Configuration

- Example config: `config.example.yaml`
- Final run config: `<config.yaml or run-specific config path>`

## How to run

```bash
python experiments/<experiment_slug>/run.py --config experiments/<experiment_slug>/config.yaml
```

## Outputs

Raw outputs belong under `outputs/` and are ignored by default. Promote only durable summaries, figures, or tables into tracked files such as `RESULT_REPORT.md` when they are ready to be part of the repository narrative.

## Results

- Final report: `RESULT_REPORT.md`
- Key metric(s): `<metric name and target>`
- Reproduction command: `<exact command>`

## Decisions / links

- Plan: `plan.md`
- Related docs: `<docs/...>`
- Related data or benchmark manifest: `<data/...>`
