"""Synthetic integration tests for the RQ3 CLI and human audit scorer."""

from __future__ import annotations

import csv
import json
import subprocess
import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.run_rq3 as run_rq3
from scripts.rq3_score_audit import score_audit
from src.explain.audit import write_audit_template


def test_test_period_guard_fails_before_opening_data(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        run_rq3.main(
            ["--period", "test", "--data", str(tmp_path / "missing"), "--out", str(tmp_path / "out")]
        )

    assert exc.value.code == 2
    assert "test-period access requires --final" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_final_freeze_guard_detects_dirty_files_and_logs_override(monkeypatch) -> None:
    def dirty_status(*args, **kwargs):
        return SimpleNamespace(stdout=" M configs/rq3_prompt.txt\n")

    monkeypatch.setattr(run_rq3.subprocess, "run", dirty_status)
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        run_rq3._check_final_freeze(allow_dirty=False)

    assert run_rq3._check_final_freeze(allow_dirty=True) == (
        ["configs/rq3_prompt.txt"],
        True,
    )


def test_final_run_requires_pinned_revision_before_opening_test_data(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(run_rq3, "_check_final_freeze", lambda allow_dirty: ([], False))
    monkeypatch.setattr(
        run_rq3,
        "_load_model_config",
        lambda path: {"model_id": "fake/model", "revision": None},
    )
    args = argparse.Namespace(
        period="test",
        final=True,
        allow_dirty=False,
        generator="hf",
        model_config="model.yaml",
        data=str(tmp_path / "missing"),
    )

    with pytest.raises(ValueError, match="requires a pinned model revision"):
        run_rq3._run(args)


def test_dry_run_writes_complete_synthetic_run_and_protocol_note(tmp_path: Path) -> None:
    output = tmp_path / "rq3"

    assert run_rq3.main(["--dry-run", "--out", str(output), "--note", "team protocol note"]) == 0

    assert len((output / "explanations.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert (output / "claims.csv").is_file()
    assert (output / "audit_template.csv").is_file()
    run_record = json.loads((output / "runs" / "rq3_run.json").read_text(encoding="utf-8"))
    assert run_record["config"]["protocol_note"] == "team protocol note"
    assert run_record["config"]["dirty"] is False
    assert run_record["git_commit"] != "unknown"


def test_audit_scorer_emits_aggregate_only_summary(tmp_path: Path) -> None:
    claims_path = tmp_path / "claims.csv"
    with claims_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("explanation_id", "article_id", "claim_id", "claim_text", "verifier_verdict"),
        )
        writer.writeheader()
        writer.writerows(
            [
                {"explanation_id": "e1", "article_id": 1, "claim_id": "c1", "claim_text": "private claim text", "verifier_verdict": "supported"},
                {"explanation_id": "e2", "article_id": 2, "claim_id": "c2", "claim_text": "another private claim", "verifier_verdict": "unsupported"},
            ]
        )
    audit_path = tmp_path / "audit.csv"
    write_audit_template(
        audit_path,
        [
            {"explanation_id": "e1", "article_id": 1, "claim_id": "c1", "claim_text": "private claim text", "evidence_snapshot": "{}", "verifier_verdict": "supported", "human_label": "supported", "notes": ""},
            {"explanation_id": "e2", "article_id": 2, "claim_id": "c2", "claim_text": "another private claim", "evidence_snapshot": "{}", "verifier_verdict": "unsupported", "human_label": "unsupported", "notes": ""},
        ],
    )
    aggregate = tmp_path / "aggregate.json"

    result = score_audit(audit_path, claims_path, tmp_path / "tables", export_summary=aggregate)

    assert result["n_audited_claims"] == 2
    assert (tmp_path / "tables" / "rq3_table.md").is_file()
    aggregate_text = aggregate.read_text(encoding="utf-8")
    assert "private claim" not in aggregate_text
    assert json.loads(aggregate_text)["n_audited_claims"] == 2
