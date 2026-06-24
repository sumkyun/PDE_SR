"""Compatibility wrapper for :mod:`pdesr.main`.

The implementation lives in ``src/pdesr/main.py``.  This file preserves
legacy execution/imports while the repository transitions to a src-layout
package.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

if __name__ == "__main__":
    runpy.run_module("pdesr.main", run_name="__main__")
else:
    from pdesr.main import *  # noqa: F401,F403
