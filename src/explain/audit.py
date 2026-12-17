"""Create and validate human-audit CSVs for RQ3 explanation claims."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.eval.rq3 import HUMAN_LABELS, validate_human_labels
from src.explain.generator import PROMPT_FIELDS
from src.explain.verifier import ClaimVerdict

AUDIT_COLUMNS = (
    "explanation_id",
    "article_id",
    "claim_id",
    "claim_text",
    "evidence_snapshot",
    "verifier_verdict",
    "human_label",
    "notes",
)


def _claim_row(claim: Any) -> dict[str, Any]:
    if isinstance(claim, ClaimVerdict):
        return {
            "explanation_id": claim.explanation_id,
            "claim_id": claim.claim_id,
            "claim_text": claim.text,
            "verifier_verdict": claim.verdict,
        }
    if isinstance(claim, Mapping):
        return {
            "explanation_id": str(claim.get("explanation_id", "")),
            "claim_id": str(claim.get("claim_id", "")),
            "claim_text": str(claim.get("claim_text", claim.get("text", ""))),
            "verifier_verdict": str(claim.get("verifier_verdict", claim.get("verdict", ""))),
        }
    raise TypeError("claims must be ClaimVerdict objects or mappings")


def build_audit_rows(
    explanations: Sequence[Mapping[str, Any]],
    claims: Sequence[Any],
    evidence_table: Mapping[int, Any],
    *,
    audit_n: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Choose explanations uniformly and attach every claim plus five-field evidence."""
    if audit_n < 1:
        raise ValueError("audit_n must be positive")
    explanation_by_id: dict[str, Mapping[str, Any]] = {}
    for row in explanations:
        explanation_id = str(row.get("explanation_id", ""))
        if not explanation_id:
            raise ValueError("each explanation must have an explanation_id")
        if explanation_id in explanation_by_id:
            raise ValueError(f"duplicate explanation_id: {explanation_id}")
        explanation_by_id[explanation_id] = row

    claims_by_explanation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for claim in claims:
        row = _claim_row(claim)
        if row["explanation_id"] not in explanation_by_id:
            raise ValueError(f"claim refers to unknown explanation_id {row['explanation_id']!r}")
        claims_by_explanation[row["explanation_id"]].append(row)

    ids = sorted(explanation_by_id)
    selected_count = min(audit_n, len(ids))
    if selected_count == 0:
        return []
    selected = np.random.default_rng(seed).choice(ids, size=selected_count, replace=False).tolist()

    rows: list[dict[str, Any]] = []
    for explanation_id in selected:
        explanation = explanation_by_id[explanation_id]
        article_id = int(explanation["article_id"])
        if article_id not in evidence_table:
            raise ValueError(f"no catalogue evidence for article_id {article_id}")
        evidence = evidence_table[article_id]
        snapshot = {
            field: getattr(evidence, field)
            for field in PROMPT_FIELDS
        }
        for claim in claims_by_explanation[explanation_id]:
            row = {
                "explanation_id": explanation_id,
                "article_id": article_id,
                "claim_id": claim["claim_id"],
                "claim_text": claim["claim_text"],
                "evidence_snapshot": json.dumps(snapshot, ensure_ascii=False, sort_keys=True),
                "verifier_verdict": claim["verifier_verdict"],
                "human_label": "",
                "notes": "",
            }
            rows.append(row)
    return rows


def write_audit_template(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write the blank human-label audit template with a stable column order."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return destination


def load_filled_audit(path: str | Path) -> list[dict[str, str]]:
    """Read a completed audit CSV and reject missing or invalid human labels."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [column for column in AUDIT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"audit CSV is missing required columns: {', '.join(missing)}")
    rows = frame.loc[:, list(AUDIT_COLUMNS)].to_dict(orient="records")
    validate_human_labels(rows)
    return rows
