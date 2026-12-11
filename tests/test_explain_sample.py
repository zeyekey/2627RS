"""Synthetic tests for RQ3 sampling and test-period leakage guards."""

from __future__ import annotations

import pandas as pd
import pytest

from src.explain.sample import read_period_transactions, sample_items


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


def test_validation_sampling_is_order_independent_unique_and_seeded() -> None:
    transactions = pd.DataFrame(
        {"t_dat": ["2020-01-04"] * 25, "article_id": list(range(100, 125))}
    )
    shuffled = transactions.sample(frac=1, random_state=7).reset_index(drop=True)

    sample = sample_items(transactions, "validation", 7, 42, split_config=SPLIT)
    shuffled_sample = sample_items(shuffled, "validation", 7, 42, split_config=SPLIT)

    assert sample == shuffled_sample
    assert len(sample) == len(set(sample)) == 7
    assert sample != sample_items(transactions, "validation", 7, 43, split_config=SPLIT)


def test_validation_sampling_excludes_test_only_items() -> None:
    selected = sample_items(sample_transactions(), "validation", 2, 42, split_config=SPLIT)
    assert set(selected) == {20, 21}


def test_test_period_is_rejected_before_empty_frame_is_read() -> None:
    with pytest.raises(PermissionError, match="final=True"):
        sample_items(pd.DataFrame(), "test", 1, 42, split_config=SPLIT)


def test_test_sample_requires_final_and_uses_only_test_dates() -> None:
    selected = sample_items(
        sample_transactions(), "test", 2, 42, split_config=SPLIT, final=True
    )
    assert len(selected) == len(set(selected)) == 2
    assert set(selected) == {30, 31}


def test_missing_period_key_raises_value_error() -> None:
    incomplete_split = {key: value for key, value in SPLIT.items() if key != "val_end"}
    with pytest.raises(ValueError, match="val_end"):
        sample_items(
            sample_transactions(), "validation", 1, 42, split_config=incomplete_split
        )


def test_validation_end_is_inclusive_through_2359() -> None:
    transactions = pd.DataFrame(
        {
            "t_dat": ["2020-01-05 23:59:00", "2020-01-06 00:00:00"],
            "article_id": [50, 60],
        }
    )
    selected = sample_items(transactions, "validation", 1, 42, split_config=SPLIT)
    assert selected == [50]


def test_purchase_sampling_weights_by_frequency() -> None:
    transactions = pd.DataFrame(
        {
            "t_dat": ["2020-01-04"] * 1020,
            "article_id": [1] * 1000 + list(range(2, 22)),
        }
    )
    article_big_id_count = sum(
        sample_items(
            transactions, "validation", 1, seed, split_config=SPLIT, unit="article"
        )[0]
        == 1
        for seed in range(100)
    )
    purchase_big_id_count = sum(
        sample_items(
            transactions, "validation", 1, seed, split_config=SPLIT, unit="purchase"
        )[0]
        == 1
        for seed in range(100)
    )

    assert purchase_big_id_count > 80
    assert purchase_big_id_count > 5 * article_big_id_count


def test_too_many_requested_items_raises_value_error() -> None:
    with pytest.raises(ValueError, match="only 2 unique articles"):
        sample_items(sample_transactions(), "validation", 3, 42, split_config=SPLIT)


def test_csv_reader_filters_to_validation_period(tmp_path) -> None:
    path = tmp_path / "transactions.csv"
    pd.DataFrame(
        {
            "t_dat": ["2020-01-04", "2020-01-05", "2020-01-06"],
            "article_id": [20, 21, 30],
            "unused_column": ["x", "y", "z"],
        }
    ).to_csv(path, index=False, encoding="utf-8")

    period_rows = read_period_transactions(path, SPLIT, "validation")

    assert period_rows["article_id"].tolist() == [20, 21]
    assert str(period_rows["article_id"].dtype) == "int32"
    assert period_rows["t_dat"].max() == pd.Timestamp("2020-01-05")


def test_csv_test_guard_fires_before_reading_file(tmp_path, monkeypatch) -> None:
    def fail_if_read(*args, **kwargs):
        raise AssertionError("CSV reader must not be called without final=True")

    monkeypatch.setattr(pd, "read_csv", fail_if_read)
    with pytest.raises(PermissionError, match="final=True"):
        read_period_transactions(tmp_path / "missing.csv", SPLIT, "test")
