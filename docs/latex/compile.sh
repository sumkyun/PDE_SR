#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
latexmk -xelatex -interaction=nonstopmode -halt-on-error pdesr_experiment_summary.tex
cp main.pdf pdesr_experiment_summary.pdf
