"""Sample unique article IDs from one configured evaluation period."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import pandas as pd


def sample_items(
    transactions: pd.DataFrame,
    period: Literal["validation", "test"],
    n: int,
    seed: int,
    *,
    split_config: Mapping[str, Any] | None = None,
    final: bool = False,
) -> list[int]:
    """Return ``n`` reproducible unique article IDs from validation or test purchases.

    If ``split_config`` is supplied, ``transactions`` is the full frame and rows
    are selected using its frozen period bounds. Otherwise, ``transactions`` must
    already contain only the requested period. Test rows cannot be selected without
    the explicit ``final=True`` opt-in.
    """
    if period not in {"validation", "test"}:
        raise ValueError("period must be 'validation' or 'test'")
    if period == "test" and not final:
        raise PermissionError("test-period sampling requires final=True")
    if n < 1:
        raise ValueError("n must be positive")
    if "t_dat" not in transactions.columns or "article_id" not in transactions.columns:
        raise ValueError("transactions must contain t_dat and article_id columns")

    period_transactions = transactions
    if split_config is not None:
        start_key, end_key = (
            ("val_start", "val_end")
            if period == "validation"
            else ("test_start", "test_end")
        )
        if start_key not in split_config or end_key not in split_config:
            raise ValueError(f"split config must contain {start_key} and {end_key}")

        start = pd.Timestamp(split_config[start_key])
        end_exclusive = pd.Timestamp(split_config[end_key]) + pd.Timedelta(days=1)
        dates = pd.to_datetime(transactions["t_dat"], errors="raise")
        period_transactions = transactions.loc[(dates >= start) & (dates < end_exclusive)]

    candidates = period_transactions["article_id"].dropna().drop_duplicates()
    if len(candidates) < n:
        raise ValueError(f"requested {n} items but period contains only {len(candidates)} unique articles")

    selected = candidates.sample(n=n, random_state=seed, replace=False)
    return [int(article_id) for article_id in selected.tolist()]
