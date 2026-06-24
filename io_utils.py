"""Compatibility wrapper for :mod:`pdesr.io_utils`.

The implementation lives in ``src/pdesr/io_utils.py``.  This file preserves
legacy imports such as ``import io_utils`` while the repository transitions to a
src-layout package.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pdesr.io_utils import *  # noqa: F401,F403
