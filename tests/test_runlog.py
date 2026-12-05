"""Synthetic checks for the run JSON record; not yet run on real data."""

import json

from src.eval.runlog import write_run_log


def test_run_log_records_reproducibility_fields(tmp_path) -> None:
    path = write_run_log(
        tmp_path / "run.json",
        config={"split": "validation"},
        seed=42,
        metrics={"map@12": 0.25},
        cwd=tmp_path,
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["config"] == {"split": "validation"}
    assert record["seed"] == 42
    assert "date_utc" in record
    assert "git_commit" in record
    assert record["metrics"] == {"map@12": 0.25}
