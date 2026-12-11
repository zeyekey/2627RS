"""Read one evaluation period and sample purchased article IDs reproducibly."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

Period = Literal["validation", "test"]
SamplingUnit = Literal["article", "purchase"]
TRANSACTION_CHUNK_SIZE = 1_000_000


def _period_bounds(
    split_config: Mapping[str, Any], period: Period
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return inclusive start and exclusive end timestamps from frozen split dates."""
    start_key, end_key = (
        ("val_start", "val_end") if period == "validation" else ("test_start", "test_end")
    )
    missing = [key for key in (start_key, end_key) if key not in split_config]
    if missing:
        raise ValueError(f"split config missing period keys: {', '.join(missing)}")

    start = pd.Timestamp(split_config[start_key])
    end_exclusive = pd.Timestamp(split_config[end_key]) + pd.Timedelta(days=1)
    if start >= end_exclusive:
        raise ValueError(f"split config has an invalid {period} date range")
    return start, end_exclusive


def _check_period_and_final(period: str, final: bool) -> Period:
    """Validate period and enforce the final-only test guard before reading data."""
    if period not in {"validation", "test"}:
        raise ValueError("period must be 'validation' or 'test'")
    if period == "test" and not final:
        raise PermissionError("test-period access requires final=True")
    return "validation" if period == "validation" else "test"


def read_period_transactions(
    transactions_csv: str | Path,
    split_config: Mapping[str, Any],
    period: Period,
    *,
    final: bool = False,
) -> pd.DataFrame:
    """Read only the needed transaction columns and retain rows in one split period.

    Test requests without ``final=True`` fail before the CSV path is opened.
    Returned columns are ``t_dat`` (datetime64) and ``article_id`` (int32).
    """
    selected_period = _check_period_and_final(period, final)
    start, end_exclusive = _period_bounds(split_config, selected_period)

    kept_chunks: list[pd.DataFrame] = []
    chunks = pd.read_csv(
        Path(transactions_csv),
        usecols=["t_dat", "article_id"],
        dtype={"article_id": "int32"},
        parse_dates=["t_dat"],
        chunksize=TRANSACTION_CHUNK_SIZE,
        encoding="utf-8",
    )
    for chunk in chunks:
        dates = chunk["t_dat"]
        in_period = (dates >= start) & (dates < end_exclusive)
        if in_period.any():
            kept_chunks.append(chunk.loc[in_period, ["t_dat", "article_id"]].copy())

    if not kept_chunks:
        return pd.DataFrame(
            {
                "t_dat": pd.Series(dtype="datetime64[ns]"),
                "article_id": pd.Series(dtype="int32"),
            }
        )
    return pd.concat(kept_chunks, ignore_index=True)


def sample_items(
    transactions: pd.DataFrame,
    period: Period,
    n: int,
    seed: int,
    *,
    split_config: Mapping[str, Any],
    final: bool = False,
    unit: SamplingUnit = "article",
) -> list[int]:
    """Sample unique article IDs from a configured period using an explicit RNG.

    ``transactions`` may be a full frame or a period frame; when full, dates are
    filtered using ``split_config``. ``unit="article"`` samples uniformly over
    distinct IDs; ``unit="purchase"`` weights each ID by its period purchase count.
    Callers should include ``unit`` in the run log. Test sampling requires
    ``final=True`` and is rejected before transaction rows are accessed.
    """
    selected_period = _check_period_and_final(period, final)
    if unit not in {"article", "purchase"}:
        raise ValueError("unit must be 'article' or 'purchase'")
    if n < 1:
        raise ValueError("n must be positive")
    start, end_exclusive = _period_bounds(split_config, selected_period)
    if "t_dat" not in transactions.columns or "article_id" not in transactions.columns:
        raise ValueError("transactions must contain t_dat and article_id columns")

    dates = pd.to_datetime(transactions["t_dat"], errors="raise")
    period_rows = transactions.loc[(dates >= start) & (dates < end_exclusive)]
    counts = period_rows["article_id"].value_counts(sort=False, dropna=True)
    ids = np.sort(counts.index.to_numpy(dtype=np.int64))
    if len(ids) < n:
        raise ValueError(f"requested {n} items but period contains only {len(ids)} unique articles")

    probabilities = None
    if unit == "purchase":
        weights = counts.reindex(ids).to_numpy(dtype=np.float64)
        probabilities = weights / weights.sum()
    selected = np.random.default_rng(seed).choice(ids, size=n, replace=False, p=probabilities)
    return [int(article_id) for article_id in selected.tolist()]
