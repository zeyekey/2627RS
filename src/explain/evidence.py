"""Load the catalogue attributes permitted as evidence for RQ3 explanations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ATTRIBUTE_COLUMNS = (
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
EVIDENCE_COLUMNS = ("article_id", *ATTRIBUTE_COLUMNS)


@dataclass(frozen=True)
class ArticleEvidence:
    """The allowed catalogue fields for one article; missing attributes are None."""

    article_id: int
    product_type_name: str | None
    product_group_name: str | None
    colour_group_name: str | None
    perceived_colour_value_name: str | None
    graphical_appearance_name: str | None
    department_name: str | None
    section_name: str | None
    garment_group_name: str | None
    detail_desc: str | None


def load_evidence_table(articles_csv: str | Path) -> dict[int, ArticleEvidence]:
    """Read only the RQ3 evidence columns and return articles keyed by integer ID.

    ``detail_desc`` and other missing catalogue attributes are represented as None.
    """
    import pandas as pd

    frame = pd.read_csv(articles_csv, usecols=list(EVIDENCE_COLUMNS))
    frame = frame.loc[:, list(EVIDENCE_COLUMNS)]

    evidence: dict[int, ArticleEvidence] = {}
    for row in frame.itertuples(index=False, name=None):
        article_id = int(row[0])
        if article_id in evidence:
            raise ValueError(f"duplicate article_id in catalogue: {article_id}")
        attributes = {
            column: None if pd.isna(value) else str(value)
            for column, value in zip(ATTRIBUTE_COLUMNS, row[1:])
        }
        evidence[article_id] = ArticleEvidence(article_id=article_id, **attributes)
    return evidence
