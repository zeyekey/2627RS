"""Ranking metrics for full-catalogue retrieval (no sampled negatives).

Missing purchases are treated as unknown, not as negatives (implicit feedback / MNAR).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def average_precision_at_k(
    predictions: Sequence[Any],
    relevant: set[Any] | frozenset[Any],
    k: int = 12,
) -> float:
    """Kaggle MAP@K average precision: denominator is ``min(|relevant|, k)``."""
    if not relevant or k <= 0:
        return 0.0

    hits = 0
    score = 0.0
    for rank, item in enumerate(predictions[:k], start=1):
        if item in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), k)


def mean_average_precision_at_k(
    recommendations: Mapping[Any, Sequence[Any]],
    truth: Mapping[Any, set[Any] | frozenset[Any]],
    k: int = 12,
) -> float:
    """Mean of AP@K over users that have at least one relevant item in ``truth``."""
    scores: list[float] = []
    for user_id, relevant in truth.items():
        if not relevant:
            continue
        preds = recommendations.get(user_id, [])
        scores.append(average_precision_at_k(preds, relevant, k))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def recall_at_k(
    predictions: Sequence[Any],
    relevant: set[Any] | frozenset[Any],
    k: int,
) -> float:
    """Fraction of relevant items recovered in the top-``k`` predictions."""
    if not relevant or k <= 0:
        return 0.0
    predicted = set(predictions[:k])
    return len(predicted & relevant) / len(relevant)


def catalogue_coverage(
    recommendations: Mapping[Any, Sequence[Any]],
    k: int,
    catalogue_size: int,
) -> float:
    """Distinct articles in any top-``k`` list, divided by the catalogue size."""
    if catalogue_size <= 0 or k <= 0:
        return 0.0
    distinct: set[Any] = set()
    for predictions in recommendations.values():
        distinct.update(predictions[:k])
    return len(distinct) / catalogue_size


def exposure_gini(counts: Mapping[Any, int], catalogue_size: int) -> float:
    """Gini of top-k exposure over the full catalogue, zeros included.

    Items in ``counts`` are the articles that appear at least once. The remaining
    catalogue rows are zeros. Sorted ascending, with ``y_i`` at rank ``i`` from 1,

        G = (2 * sum_i i * y_i) / (n * sum y) - (n + 1) / n

    ``(0, 0, 0, 4)`` gives 0.75. Equal counts give 0.
    """
    positives = sorted(int(count) for count in counts.values() if int(count) > 0)
    n = max(int(catalogue_size), len(positives))
    total = sum(positives)
    if n <= 1 or total <= 0:
        return 0.0
    zeros = n - len(positives)
    weighted = 0
    for offset, count in enumerate(positives, start=1):
        weighted += (zeros + offset) * count
    return (2 * weighted) / (n * total) - (n + 1) / n
