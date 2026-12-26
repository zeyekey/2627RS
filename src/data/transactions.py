"""Read H&M transactions for a validation run.

Rows on or after ``exclude_from`` are dropped inside each chunk. They are not
counted, logged, or returned. The reserved test week uses this cutoff.
"""

from __future__ import annotations

import gc
from datetime import date, datetime
from pathlib import Path
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.data.split import split_transactions


def _as_timestamp(value: date | datetime | str) -> np.datetime64:
    return np.datetime64(pd.Timestamp(value).to_datetime64())


def load_transactions(
    path: str | Path,
    *,
    exclude_from: date | datetime | str | None = None,
    nrows: int | None = None,
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    """Load ``t_dat``, ``customer_id`` and ``article_id``.

    ``exclude_from`` drops every row with ``t_dat`` on that day or later before
    the row can enter the result. ``nrows`` counts kept rows only.
    """
    cutoff = None if exclude_from is None else _as_timestamp(exclude_from)
    customer_to_code: dict[str, int] = {}
    cust_chunks: list[np.ndarray] = []
    art_chunks: list[np.ndarray] = []
    date_chunks: list[np.ndarray] = []
    kept = 0

    reader = pd.read_csv(
        path,
        usecols=["t_dat", "customer_id", "article_id"],
        dtype={"article_id": "int32", "customer_id": "string"},
        parse_dates=["t_dat"],
        chunksize=chunksize,
    )
    for chunk in reader:
        if cutoff is not None:
            keep = chunk["t_dat"].to_numpy(dtype="datetime64[ns]") < cutoff
            chunk = chunk.loc[keep]
        if chunk.empty:
            continue
        if nrows is not None and kept + len(chunk) > nrows:
            chunk = chunk.iloc[: nrows - kept]
        codes, uniques = pd.factorize(chunk["customer_id"], sort=False)
        local_to_global = np.empty(len(uniques), dtype=np.int32)
        for i, uid in enumerate(uniques):
            key = str(uid)
            global_code = customer_to_code.get(key)
            if global_code is None:
                global_code = len(customer_to_code)
                customer_to_code[key] = global_code
            local_to_global[i] = global_code
        cust_chunks.append(local_to_global[codes])
        art_chunks.append(np.ascontiguousarray(chunk["article_id"].to_numpy(dtype=np.int32, copy=True)))
        date_chunks.append(np.ascontiguousarray(chunk["t_dat"].to_numpy(dtype="datetime64[ns]", copy=True)))
        kept += len(chunk)
        del chunk
        if nrows is not None and kept >= nrows:
            break
    del reader
    gc.collect()

    if not cust_chunks:
        return pd.DataFrame(
            {
                "t_dat": pd.Series(dtype="datetime64[ns]"),
                "customer_id": pd.Series(dtype="category"),
                "article_id": pd.Series(dtype="int32"),
            }
        )

    cust_codes = np.concatenate(cust_chunks)
    articles = np.concatenate(art_chunks)
    dates = np.concatenate(date_chunks)
    categories = [""] * len(customer_to_code)
    for cid, code in customer_to_code.items():
        categories[code] = cid
    del cust_chunks, art_chunks, date_chunks, customer_to_code
    gc.collect()
    frame = pd.DataFrame(
        {
            "t_dat": pd.Series(dates, dtype="datetime64[ns]", copy=False),
            "customer_id": pd.Categorical.from_codes(cust_codes, categories=categories),
            "article_id": pd.Series(articles, dtype="int32", copy=False),
        }
    )
    return frame


def load_demo_frame(
    csv_path: str | Path,
    split_cfg: dict,
    user_ids: list[str],
    *,
    recent_days: int = 30,
    chunksize: int = 1_000_000,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Small train frame for popularity / repurchase demos.

    Keeps every pre-test row of ``user_ids`` plus all users' rows from the last
    ``recent_days`` before the train end. Popularity windows up to ``recent_days``
    and the demo users' histories are identical to the full frame. Rows on or
    after ``test_start`` and validation-week rows are never kept.
    """
    train_end = pd.Timestamp(split_cfg["train_end"]).normalize()
    recent_start = train_end - pd.Timedelta(days=recent_days - 1)
    wanted = set(user_ids)
    pieces: list[pd.DataFrame] = []
    reader = pd.read_csv(
        csv_path,
        usecols=["t_dat", "customer_id", "article_id"],
        dtype={"article_id": "int32", "customer_id": "string"},
        parse_dates=["t_dat"],
        chunksize=chunksize,
    )
    for number, chunk in enumerate(reader, 1):
        if progress:
            progress(f"Reading purchase history in small blocks · block {number}.")
        in_train = chunk["t_dat"] <= train_end
        mine = chunk["customer_id"].isin(wanted)
        recent = chunk["t_dat"] >= recent_start
        keep = in_train & (mine | recent)
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
        del chunk
    del reader
    gc.collect()
    if not pieces:
        return pd.DataFrame(
            {
                "t_dat": pd.Series(dtype="datetime64[ns]"),
                "customer_id": pd.Series(dtype="string"),
                "article_id": pd.Series(dtype="int32"),
            }
        )
    frame = pd.concat(pieces, ignore_index=True)
    frame["customer_id"] = frame["customer_id"].astype(str)
    return frame


def load_validation_frames(
    csv_path: str | Path,
    split_cfg: dict,
    *,
    final: bool = False,
    nrows: int | None = None,
    chunksize: int = 1_000_000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train and validation frames.

    Without ``final``, rows on or after ``test_start`` are dropped while reading
    and the returned test frame is empty. ``final`` is the only path that keeps
    the reserved week.
    """
    exclude_from = None if final else split_cfg["test_start"]
    transactions = load_transactions(
        csv_path,
        exclude_from=exclude_from,
        nrows=nrows,
        chunksize=chunksize,
    )
    train, validation, test = split_transactions(transactions, split_cfg)
    del transactions
    gc.collect()
    if not final and len(test) != 0:
        raise RuntimeError("validation load kept rows from the reserved test period")
    return train, validation, test
