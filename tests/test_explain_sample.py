"""Synthetic tests for RQ3 period-safe item sampling; no real H&M rows."""

from __future__ import annotations

import pandas as pd
import pytest

from src.explain.sample import sample_items


SPLIT = {
    "train_end": "2020-01-03",
    "val_start": "2020-01-04",
    "val_end": "2020-01-05",
    "test_start": "2020-01-06",
    "test_end": "2020-01-07",
}


def sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t_dat": [
                "2020-01-03",
                "2020-01-04",
                "2020-01-04",
                "2020-01-05",
                "2020-01-06",
                "2020-01-07",
            ],
            "article_id": [10, 20, 20, 21, 30, 31],
        }
    )


def test_validation_sample_is_unique_reproducible_and_period_limited() -> None:
    transactions = sample_transactions()
    first = sample_items(transactions, "validation", 2, 42, split_config=SPLIT)
    second = sample_items(transactions, "validation", 2, 42, split_config=SPLIT)

    assert first == second
    assert len(first) == len(set(first)) == 2
    assert set(first) <= {20, 21}


def test_test_period_is_rejected_before_transaction_rows_are_read() -> None:
    class UnreadableTransactions:
        @property
        def columns(self):
            raise AssertionError("test transactions must not be read before final=True")

    with pytest.raises(PermissionError, match="final=True"):
        sample_items(UnreadableTransactions(), "test", 1, 42, split_config=SPLIT)  # type: ignore[arg-type]


def test_test_sample_requires_final_flag_and_uses_only_test_dates() -> None:
    selected = sample_items(
        sample_transactions(), "test", 2, 42, split_config=SPLIT, final=True
    )
    assert len(selected) == len(set(selected)) == 2
    assert set(selected) == {30, 31}


def test_sample_accepts_an_already_filtered_period_frame() -> None:
    validation_transactions = sample_transactions().iloc[1:4]
    selected = sample_items(validation_transactions, "validation", 2, 42)
    assert len(selected) == len(set(selected)) == 2
    assert set(selected) <= {20, 21}
