"""Item-level Recall@K for consumer-to-shop retrieval (RQ1)."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def first_hit_rank(ranked_items: np.ndarray, query_items: np.ndarray) -> np.ndarray:
    """0-based rank of the first gallery image of the query's item; ``inf`` if none.

    ``ranked_items`` is ``(n_queries, K)`` with the item id of each retrieved gallery
    image, best first; ``query_items`` is ``(n_queries,)``.
    """
    ranked_items = np.asarray(ranked_items)
    query_items = np.asarray(query_items)
    if ranked_items.ndim != 2 or ranked_items.shape[0] != query_items.shape[0]:
        raise ValueError("ranked_items must be (n_queries, K) and match query_items")
    hits = ranked_items == query_items[:, None]
    return np.where(hits.any(axis=1), hits.argmax(axis=1), np.inf)


def item_recall_at_k(ranked_items: np.ndarray, query_items: np.ndarray, ks: Iterable[int]) -> dict[int, float]:
    """Share of queries with any shop image of their item in the top K images."""
    first = first_hit_rank(ranked_items, query_items)
    max_k = np.asarray(ranked_items).shape[1]
    out = {}
    for k in ks:
        if k > max_k:
            raise ValueError(f"K={k} exceeds the {max_k} retrieved results")
        out[int(k)] = float(np.mean(first < k))
    return out
