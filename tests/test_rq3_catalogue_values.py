"""Synthetic tests for the aggregate RQ3 catalogue-value exporter."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.rq3_catalogue_values import (
    VALUE_COLUMNS,
    build_synonyms,
    count_values,
    export_catalogue_values,
)
from src.explain.verifier import load_synonyms


def _articles() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product_type_name": ["T-shirt", "T-shirt", "Tee", "Pants", "Trousers", None],
            "colour_group_name": ["Gray", "Grey", "Black", "Black", "Black", ""],
            "graphical_appearance_name": ["Solid", "Solid", "Floral", "Floral", None, "Solid"],
            "department_name": ["Ladies", "Ladies", "Men", "Men", "Kids", "Kids"],
            "detail_desc": ["must not be read"] * 6,
        }
    )


def test_value_counts_are_trimmed_sorted_and_ignore_missing() -> None:
    frame = _articles()
    frame.loc[0, "product_type_name"] = " T-shirt "

    counts = count_values(frame)

    assert tuple(counts) == VALUE_COLUMNS
    assert counts["product_type_name"][:2] == [
        {"value": "T-shirt", "count": 2},
        {"value": "Pants", "count": 1},
    ]
    assert all(row["value"] for rows in counts.values() for row in rows)


def test_synonyms_merge_only_pairs_that_both_exist() -> None:
    synonyms = build_synonyms(count_values(_articles()))

    product_entries = synonyms["product_type"]
    assert any(set(aliases) == {"T-shirt", "Tee"} for aliases in product_entries.values())
    assert any(set(aliases) == {"Pants", "Trousers"} for aliases in product_entries.values())
    assert any(set(aliases) == {"Gray", "Grey"} for aliases in synonyms["colour"].values())
    assert not any("hoodie" in " ".join(aliases).casefold() for aliases in product_entries.values())


def test_export_writes_only_aggregate_csvs_and_optional_synonym_yaml(tmp_path) -> None:
    source = tmp_path / "articles.csv"
    _articles().to_csv(source, index=False, encoding="utf-8")
    output = tmp_path / "outputs" / "rq3"
    synonym_path = tmp_path / "configs" / "rq3_synonyms.yaml"

    export_catalogue_values(source, output, synonyms_out=synonym_path)

    for column in VALUE_COLUMNS:
        saved = pd.read_csv(output / f"catalogue_values_{column}.csv", encoding="utf-8")
        assert list(saved.columns) == ["value", "count"]
    generated = synonym_path.read_text(encoding="utf-8")
    assert generated.startswith("# STARTER TABLE, generated; to be reviewed by the team.")
    assert "must not be read" not in generated
    loaded = load_synonyms(synonym_path)
    assert set(loaded) == {"colour", "product_type", "pattern", "department"}
    assert any(set(aliases) == {"Gray", "Grey"} for aliases in loaded["colour"].values())


def test_missing_catalogue_column_has_clear_error() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        count_values(pd.DataFrame({"product_type_name": ["Dress"]}))
