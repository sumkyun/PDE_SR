"""Compatibility wrapper for :mod:`pdesr.eval_report`.

The implementation lives in ``src/pdesr/eval_report.py``.  This file preserves
legacy imports such as ``import eval_report`` while the repository transitions to a
src-layout package.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pdesr.eval_report import *  # noqa: F401,F403
