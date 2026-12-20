"""Helpers for building ground truth and cold-start MAP slices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from src.eval.metrics import (
    catalogue_coverage,
    exposure_gini,
    mean_average_precision_at_k,
    recall_at_k,
)


def truth_by_user(transactions: pd.DataFrame) -> dict[Any, set[Any]]:
    """Map each customer_id to the set of article_ids purchased in ``transactions``."""
    if transactions.empty:
        return {}
    grouped = transactions.groupby("customer_id", observed=True)["article_id"].apply(set)
    return {user_id: set(items) for user_id, items in grouped.items()}


def item_purchase_counts(train: pd.DataFrame) -> pd.Series:
    """Purchase counts per article_id from the fit window only (no leakage)."""
    if train.empty:
        return pd.Series(dtype="int64")
    return train["article_id"].value_counts()


def cold_item_ids(
    counts: pd.Series,
    max_purchases: int,
    *,
    also_check: set[Any] | None = None,
) -> set[Any]:
    """Articles with at most ``max_purchases`` purchases in the counting window.

    Items in ``also_check`` that never appear in ``counts`` are treated as 0
    purchases (cold when ``max_purchases >= 0``), matching the explore-script
    ``map(...).fillna(0)`` convention. Counts must come from train (or train+val
    on a final fit), never from the evaluation week.
    """
    cold: set[Any] = set()
    if not counts.empty:
        cold.update(counts[counts <= max_purchases].index.tolist())
    if also_check and max_purchases >= 0:
        for item in also_check:
            if item not in counts.index:
                cold.add(item)
    return cold


def filter_truth_to_items(
    truth: Mapping[Any, set[Any]],
    items: set[Any],
) -> dict[Any, set[Any]]:
    """Keep only relevant items that belong to ``items``; drop users with an empty set."""
    out: dict[Any, set[Any]] = {}
    for user_id, relevant in truth.items():
        kept = relevant & items
        if kept:
            out[user_id] = kept
    return out


def mean_recall_at_k(
    recommendations: Mapping[Any, Sequence[Any]],
    truth: Mapping[Any, set[Any] | frozenset[Any]],
    k: int = 12,
) -> float:
    """Mean Recall@K over users with non-empty truth (same user filter as MAP)."""
    scores: list[float] = []
    for user_id, relevant in truth.items():
        if not relevant:
            continue
        scores.append(recall_at_k(recommendations.get(user_id, []), relevant, k))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def map_overall_and_cold(
    recommendations: Mapping[Any, Sequence[Any]],
    truth: Mapping[Any, set[Any]],
    *,
    cold_items: set[Any],
    k: int = 12,
) -> dict[str, float]:
    """MAP@K and Recall@K overall, plus MAP slices for cold and warm items."""
    overall = mean_average_precision_at_k(recommendations, truth, k)
    overall_recall = mean_recall_at_k(recommendations, truth, k)
    cold_truth = filter_truth_to_items(truth, cold_items)
    cold = mean_average_precision_at_k(recommendations, cold_truth, k) if cold_truth else 0.0
    warm_items = set().union(*truth.values()) - cold_items if truth else set()
    warm_truth = filter_truth_to_items(truth, warm_items)
    warm = mean_average_precision_at_k(recommendations, warm_truth, k) if warm_truth else 0.0
    return {
        "map@12": float(overall),
        "recall@12": float(overall_recall),
        "map@12_cold": float(cold),
        "map@12_warm": float(warm),
        "n_users": float(sum(1 for rel in truth.values() if rel)),
        "n_users_cold": float(len(cold_truth)),
    }


def slice_metrics(
    recommendations: Mapping[Any, Sequence[Any]],
    truth: Mapping[Any, set[Any]],
    *,
    cold_items: set[Any],
    cold_users: set[Any],
    ks: Sequence[int],
    beyond_ks: Sequence[int],
    catalogue_size: int,
) -> dict[str, float]:
    """MAP and Recall at each K, plus coverage and exposure Gini.

    Cold-item slices restrict the relevant set. Cold users stay in the overall
    denominator; their own MAP and Recall are an extra side row. One top-list
    per user is enough: each K is a prefix of that list.
    """
    active = {user: items for user, items in truth.items() if items}
    cold_truth = filter_truth_to_items(active, cold_items)
    warm_items: set[Any] = set()
    for items in active.values():
        warm_items.update(items)
    warm_items -= cold_items
    warm_truth = filter_truth_to_items(active, warm_items)
    cold_user_truth = {user: items for user, items in active.items() if user in cold_users}

    def _map(bucket: Mapping[Any, set[Any]], k: int) -> float:
        if not bucket:
            return 0.0
        return float(mean_average_precision_at_k(recommendations, bucket, k))

    def _recall(bucket: Mapping[Any, set[Any]], k: int) -> float:
        if not bucket:
            return 0.0
        return float(mean_recall_at_k(recommendations, bucket, k))

    result: dict[str, float] = {
        "n_users": float(len(active)),
        "n_users_cold_item": float(len(cold_truth)),
        "n_users_warm_item": float(len(warm_truth)),
        "n_users_cold_user": float(len(cold_user_truth)),
    }
    for k in ks:
        result[f"map@{k}"] = _map(active, k)
        result[f"recall@{k}"] = _recall(active, k)
        result[f"map@{k}_cold"] = _map(cold_truth, k)
        result[f"map@{k}_warm"] = _map(warm_truth, k)
        result[f"recall@{k}_cold"] = _recall(cold_truth, k)
        result[f"recall@{k}_warm"] = _recall(warm_truth, k)
        result[f"map@{k}_cold_user"] = _map(cold_user_truth, k)
        result[f"recall@{k}_cold_user"] = _recall(cold_user_truth, k)
    for k in beyond_ks:
        result[f"coverage@{k}"] = float(catalogue_coverage(recommendations, k, catalogue_size))
        counts: dict[Any, int] = {}
        for predictions in recommendations.values():
            for article_id in predictions[:k]:
                counts[article_id] = counts.get(article_id, 0) + 1
        result[f"gini@{k}"] = float(exposure_gini(counts, catalogue_size))
    return result
