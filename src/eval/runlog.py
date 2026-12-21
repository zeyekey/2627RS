"""Write a JSON run record for reproducibility."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _git_commit(cwd: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={cwd}", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_run_log(
    path: str | Path,
    *,
    config: dict[str, Any],
    seed: int,
    metrics: dict[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> Path:
    """Persist config, seed, UTC timestamp, and git commit under ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(cwd) if cwd is not None else Path.cwd()
    record = {
        "config": config,
        "seed": seed,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(workdir),
        "metrics": metrics or {},
    }
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return out
