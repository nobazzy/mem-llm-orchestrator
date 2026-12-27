"""Thin wrapper: the canonical demo entry point lives in mem_v3/run_demo.py.

Kept at the repository root so ``python run_demo.py`` works from the
clone root; forwards to the real implementation so there is a single
copy of the demo logic.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    _target = Path(__file__).resolve().parent / "mem_v3" / "run_demo.py"
    sys.path.insert(0, str(_target.parent))
    runpy.run_path(str(_target), run_name="__main__")
