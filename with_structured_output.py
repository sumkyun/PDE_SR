"""Compatibility wrapper for :mod:`pdesr.with_structured_output`.

The implementation lives in ``src/pdesr/with_structured_output.py``.  This file preserves
legacy imports such as ``import with_structured_output`` while the repository transitions to a
src-layout package.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pdesr.with_structured_output import *  # noqa: F401,F403
