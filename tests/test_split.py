"""Synthetic tests for date bounds and period filtering; not yet run on real data."""

from datetime import date

import pandas as pd
import pytest

from src.data.split import make_split_config, split_transactions, validate_split_config


def test_split_dates_are_contiguous_and_disjoint() -> None:
    config = make_split_config(date(2020, 9, 22))
    assert config["train_end"] == "2020-09-08"
    assert config["val_start"] == "2020-09-09"
    assert config["val_end"] == "2020-09-15"
    assert config["test_start"] == "2020-09-16"
    assert config["test_end"] == "2020-09-22"
    validate_split_config(config)


def test_split_filters_have_no_overlapping_rows() -> None:
    transactions = pd.DataFrame(
        {
            "t_dat": ["2020-09-08", "2020-09-09", "2020-09-15", "2020-09-16", "2020-09-22"],
            "article_id": [1, 2, 3, 4, 5],
        }
    )
    config = make_split_config("2020-09-22")
    train, validation, test = split_transactions(transactions, config)
    assert train.article_id.tolist() == [1]
    assert validation.article_id.tolist() == [2, 3]
    assert test.article_id.tolist() == [4, 5]
    assert len(train) + len(validation) + len(test) == len(transactions)


def test_invalid_split_order_is_rejected() -> None:
    with pytest.raises(ValueError, match="ordered"):
        validate_split_config(
            {
                "train_end": "2020-09-10",
                "val_start": "2020-09-09",
                "val_end": "2020-09-15",
                "test_start": "2020-09-16",
                "test_end": "2020-09-22",
            }
        )
