"""Fit VBPR with several BLAS threads.

``scripts/run_baselines.py`` pins OpenBLAS to one thread for the implicit solvers.
Importing it after the variables below leaves this process on the wider setting.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

_THREADS = str(os.cpu_count() or 8)
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = _THREADS

_ROOT = Path(__file__).resolve().parents[1]
# Local CUDA wheel (D:) and its pure-Python dependencies. The CUDA build
# must come first so `import torch` does not bind the CPU wheel.
for _deps in (_ROOT / ".pydeps", _ROOT / ".pydeps-cu"):
    if _deps.is_dir():
        sys.path.insert(0, str(_deps))
if "--models" not in sys.argv:
    sys.argv[1:1] = ["--models", "vbpr"]
sys.argv[0] = str(_ROOT / "scripts" / "run_baselines.py")
runpy.run_path(sys.argv[0], run_name="__main__")
