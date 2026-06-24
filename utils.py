"""Compatibility wrapper for :mod:`pdesr.utils`.

The implementation lives in ``src/pdesr/utils.py``.  This file preserves
legacy imports such as ``import utils`` while the repository transitions to a
src-layout package.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pdesr.utils import *  # noqa: F401,F403
