"""Synthetic tests for the retrieval and ranking metrics; not yet run on real data."""

import pytest

from src.eval.metrics import (
    average_precision_at_k,
    mean_average_precision_at_k,
    recall_at_k,
)


def test_map_at_12_matches_hand_computed_example() -> None:
    # Relevant items b and d occur at ranks 2 and 4: ((1/2) + (2/4)) / 3.
    assert average_precision_at_k(["a", "b", "c", "d"], {"b", "d", "z"}, 12) == pytest.approx(1 / 3)


def test_recall_at_k_matches_hand_computed_example() -> None:
    assert recall_at_k(["c", "x", "a"], {"a", "b", "c", "d"}, 3) == pytest.approx(0.5)


def test_mean_average_precision_averages_users_with_truth() -> None:
    recs = {"u1": [1, 2], "u2": [8, 7]}
    truth = {"u1": {2}, "u2": {7}}
    assert mean_average_precision_at_k(recs, truth, 12) == pytest.approx(0.5)


def test_empty_relevance_scores_zero() -> None:
    assert average_precision_at_k([1], set()) == 0.0
    assert recall_at_k([1], set(), 12) == 0.0
