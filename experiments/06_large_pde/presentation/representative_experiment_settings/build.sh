#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if command -v latexmk >/dev/null 2>&1; then
  latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
elif command -v xelatex >/dev/null 2>&1; then
  xelatex -interaction=nonstopmode -halt-on-error main.tex
  xelatex -interaction=nonstopmode -halt-on-error main.tex
elif command -v lualatex >/dev/null 2>&1; then
  lualatex -interaction=nonstopmode -halt-on-error main.tex
  lualatex -interaction=nonstopmode -halt-on-error main.tex
else
  echo "No LaTeX engine found. Install latexmk+xelatex or lualatex." >&2
  exit 127
fi
