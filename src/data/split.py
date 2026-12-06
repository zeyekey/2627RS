"""Time-based train / validation / test split for H&M transactions.

Dates are derived from a test-end day (or loaded from split_config.json).
Do not hard-code the frozen project dates in callers; read configs/split_config.json.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

_REQUIRED_KEYS = (
    "train_end",
    "val_start",
    "val_end",
    "test_start",
    "test_end",
)


def _as_date(value: date | str) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def make_split_config(
    test_end: date | str,
    *,
    test_days: int = 7,
    val_days: int = 7,
    k: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a contiguous, disjoint split ending on ``test_end``."""
    test_end_d = _as_date(test_end)
    one = timedelta(days=1)
    test_start = test_end_d - (test_days - 1) * one
    val_end = test_start - one
    val_start = val_end - (val_days - 1) * one
    train_end = val_start - one
    config: dict[str, Any] = {
        "train_end": train_end.isoformat(),
        "val_start": val_start.isoformat(),
        "val_end": val_end.isoformat(),
        "test_start": test_start.isoformat(),
        "test_end": test_end_d.isoformat(),
        "k": k,
        "seed": seed,
        "cold_item_max_train_purchases": 0,
        "cold_user_rule": "zero_fit_purchases",
    }
    validate_split_config(config)
    return config


def load_split_config(path: str | Path) -> dict[str, Any]:
    """Load a frozen split from JSON (e.g. configs/split_config.json)."""
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    validate_split_config(config)
    return config


def validate_split_config(config: dict[str, Any]) -> None:
    """Require date fields to be strictly ordered and non-overlapping."""
    missing = [key for key in _REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"split config missing keys: {missing}")

    train_end = _as_date(config["train_end"])
    val_start = _as_date(config["val_start"])
    val_end = _as_date(config["val_end"])
    test_start = _as_date(config["test_start"])
    test_end = _as_date(config["test_end"])

    ordered = train_end < val_start <= val_end < test_start <= test_end
    if not ordered:
        raise ValueError(
            "split dates must be ordered and contiguous: "
            "train_end < val_start <= val_end < test_start <= test_end"
        )


def split_transactions(
    transactions: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter rows into train / validation / test by ``t_dat`` bounds in ``config``."""
    validate_split_config(config)
    dates = pd.to_datetime(transactions["t_dat"])
    train_end = pd.Timestamp(_as_date(config["train_end"]))
    val_start = pd.Timestamp(_as_date(config["val_start"]))
    val_end = pd.Timestamp(_as_date(config["val_end"]))
    test_start = pd.Timestamp(_as_date(config["test_start"]))
    test_end = pd.Timestamp(_as_date(config["test_end"]))

    train = transactions.loc[dates <= train_end].copy()
    validation = transactions.loc[(dates >= val_start) & (dates <= val_end)].copy()
    test = transactions.loc[(dates >= test_start) & (dates <= test_end)].copy()
    return train, validation, test
