"""Compatibility wrapper for :mod:`pdesr.data_loader`.

The implementation lives in ``src/pdesr/data_loader.py``.  This file preserves
legacy imports such as ``import data_loader`` while the repository transitions to a
src-layout package.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pdesr.data_loader import *  # noqa: F401,F403
