"""Synthetic tests for RQ3 audit selection and CSV validation."""

from __future__ import annotations

import json

import pytest

from src.explain.audit import AUDIT_COLUMNS, build_audit_rows, load_filled_audit, write_audit_template
from src.explain.evidence import ArticleEvidence


def _evidence(article_id: int) -> ArticleEvidence:
    return ArticleEvidence(
        article_id=article_id,
        product_type_name="Dress",
        product_group_name="Full body",
        colour_group_name="Black",
        perceived_colour_value_name="Dark",
        graphical_appearance_name="Solid",
        department_name="Ladies",
        section_name="Dresses",
        garment_group_name="Dresses",
        detail_desc="Black dress.",
    )


def test_audit_selects_at_least_requested_explanations_and_only_prompt_fields() -> None:
    explanations = [{"explanation_id": f"e{i}", "article_id": i} for i in range(60)]
    claims = [
        {"explanation_id": f"e{i}", "claim_id": f"c{i}", "claim_text": "A black dress", "verifier_verdict": "supported"}
        for i in range(60)
    ]
    evidence = {i: _evidence(i) for i in range(60)}

    rows = build_audit_rows(explanations, claims, evidence, audit_n=50, seed=42)

    assert len({row["explanation_id"] for row in rows}) == 50
    assert tuple(rows[0]) == AUDIT_COLUMNS
    assert json.loads(rows[0]["evidence_snapshot"]) == {
        "product_type_name": "Dress",
        "colour_group_name": "Black",
        "graphical_appearance_name": "Solid",
        "department_name": "Ladies",
        "detail_desc": "Black dress.",
    }
    assert rows[0]["human_label"] == ""


def test_audit_uses_all_available_explanations_when_fewer_than_requested() -> None:
    rows = build_audit_rows(
        [{"explanation_id": "e1", "article_id": 1}],
        [{"explanation_id": "e1", "claim_id": "c1", "text": "A black dress", "verdict": "supported"}],
        {1: _evidence(1)},
        audit_n=50,
    )

    assert len({row["explanation_id"] for row in rows}) == 1


def test_audit_loader_requires_valid_filled_labels(tmp_path) -> None:
    path = tmp_path / "audit.csv"
    row = {
        "explanation_id": "e1",
        "article_id": 1,
        "claim_id": "c1",
        "claim_text": "A black dress",
        "evidence_snapshot": "{}",
        "verifier_verdict": "supported",
        "human_label": "",
        "notes": "",
    }
    write_audit_template(path, [row])

    with pytest.raises(ValueError, match="invalid human_label"):
        load_filled_audit(path)

    row["human_label"] = "supported"
    write_audit_template(path, [row])
    assert load_filled_audit(path)[0]["human_label"] == "supported"
