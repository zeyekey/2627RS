"""Synthetic tests for the RQ3 catalogue evidence loader; no real H&M rows."""

from __future__ import annotations

import pandas as pd
import pytest

from src.explain.evidence import EVIDENCE_COLUMNS, ArticleEvidence, load_evidence_table


def _article_row(article_id: int, detail_desc: object) -> dict[str, object]:
    return {
        "article_id": article_id,
        "product_type_name": "Dress",
        "product_group_name": "Garment Full body",
        "colour_group_name": "Black",
        "perceived_colour_value_name": "Dark",
        "graphical_appearance_name": "Solid",
        "department_name": "Ladies Dresses",
        "section_name": "Dresses",
        "garment_group_name": "Dresses",
        "detail_desc": detail_desc,
        "unused_column": "not evidence",
    }


def test_loader_reads_requested_fields_and_cleans_detail_desc(tmp_path) -> None:
    path = tmp_path / "articles.csv"
    pd.DataFrame(
        [
            _article_row(101, float("nan")),
            _article_row(202, ""),
            _article_row(303, "   "),
            _article_row(404, "  A black dress.  "),
        ]
    ).to_csv(path, index=False, encoding="utf-8")

    evidence = load_evidence_table(path)

    assert set(evidence) == {101, 202, 303, 404}
    assert isinstance(evidence[101], ArticleEvidence)
    assert evidence[101].colour_group_name == "Black"
    assert evidence[101].detail_desc is None
    assert evidence[202].detail_desc is None
    assert evidence[303].detail_desc is None
    assert evidence[404].detail_desc == "A black dress."
    assert tuple(EVIDENCE_COLUMNS) == (
        "article_id",
        "product_type_name",
        "product_group_name",
        "colour_group_name",
        "perceived_colour_value_name",
        "graphical_appearance_name",
        "department_name",
        "section_name",
        "garment_group_name",
        "detail_desc",
    )


def test_duplicate_article_ids_are_rejected(tmp_path) -> None:
    path = tmp_path / "duplicate_articles.csv"
    pd.DataFrame([_article_row(101, "One."), _article_row(101, "Two.")]).to_csv(
        path, index=False, encoding="utf-8"
    )

    with pytest.raises(ValueError, match="duplicate article_id"):
        load_evidence_table(path)
