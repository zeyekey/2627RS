"""Synthetic tests for the RQ3 catalogue evidence loader; no real H&M rows."""

from __future__ import annotations

import pandas as pd

from src.explain.evidence import EVIDENCE_COLUMNS, ArticleEvidence, load_evidence_table


def test_loader_reads_requested_fields_and_normalizes_missing_detail_desc(tmp_path) -> None:
    rows = [
        {
            "article_id": 101,
            "product_type_name": "Dress",
            "product_group_name": "Garment Full body",
            "colour_group_name": "Black",
            "perceived_colour_value_name": "Dark",
            "graphical_appearance_name": "Solid",
            "department_name": "Ladies Dresses",
            "section_name": "Dresses",
            "garment_group_name": "Dresses",
            "detail_desc": "A black dress.",
            "unused_column": "not evidence",
        },
        {
            "article_id": 202,
            "product_type_name": "Top",
            "product_group_name": "Garment Upper body",
            "colour_group_name": "Red",
            "perceived_colour_value_name": "Dark",
            "graphical_appearance_name": "Stripe",
            "department_name": "Ladies Tops",
            "section_name": "Tops",
            "garment_group_name": "Blouses",
            "detail_desc": None,
            "unused_column": "also not evidence",
        },
    ]
    path = tmp_path / "articles.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    evidence = load_evidence_table(path)

    assert set(evidence) == {101, 202}
    assert isinstance(evidence[101], ArticleEvidence)
    assert evidence[101].colour_group_name == "Black"
    assert evidence[101].detail_desc == "A black dress."
    assert evidence[202].detail_desc is None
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
