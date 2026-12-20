"""Synthetic checks for baseline recommenders; no real H&M rows."""

from __future__ import annotations

import pandas as pd
import pytest

from src.eval.metrics import mean_average_precision_at_k
from src.eval.ranking import cold_item_ids, item_purchase_counts, map_overall_and_cold, truth_by_user
from src.models.popularity import PopularityRecommender
from src.models.repurchase import RepurchaseRecommender
from src.models.tuning import DEFAULT_TRIAL_BUDGET, als_param_grid, popularity_param_grid


def _toy_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t_dat": pd.to_datetime(
                [
                    "2020-09-01",
                    "2020-09-02",
                    "2020-09-07",
                    "2020-09-07",
                    "2020-09-08",
                ]
            ),
            "customer_id": ["u1", "u1", "u2", "u2", "u3"],
            "article_id": [10, 20, 10, 10, 30],
        }
    )


def test_popularity_uses_recent_window_and_recommend_shape() -> None:
    model = PopularityRecommender(window_days=2)
    model.fit(_toy_transactions())
    recs = model.recommend(["u1", "u9"], k=2)
    assert list(recs) == ["u1", "u9"]
    assert recs["u1"] == recs["u9"]
    assert len(recs["u1"]) == 2
    # Last two days are 09-07 and 09-08: items 10 (twice) then 30.
    assert recs["u1"][0] == 10


def test_repurchase_prefers_user_history_then_pads() -> None:
    model = RepurchaseRecommender(window_days=7)
    model.fit(_toy_transactions())
    recs = model.recommend(["u1"], k=3)
    assert recs["u1"][:2] == [20, 10]


def test_equal_trial_budget_across_grids() -> None:
    assert len(popularity_param_grid(DEFAULT_TRIAL_BUDGET)) == DEFAULT_TRIAL_BUDGET
    assert len(als_param_grid(DEFAULT_TRIAL_BUDGET)) == DEFAULT_TRIAL_BUDGET


def test_cold_map_slice_uses_train_counts_only() -> None:
    train = _toy_transactions()
    eval_tx = pd.DataFrame(
        {
            "customer_id": ["u1", "u1"],
            "article_id": [10, 99],
            "t_dat": pd.to_datetime(["2020-09-09", "2020-09-09"]),
        }
    )
    counts = item_purchase_counts(train)
    assert 99 not in counts.index
    assert 10 not in cold_item_ids(counts, max_purchases=0)

    truth = truth_by_user(eval_tx)
    recs = {"u1": [99, 10, 20]}
    cold = cold_item_ids(
        counts,
        max_purchases=0,
        also_check={item for items in truth.values() for item in items},
    )
    assert 99 in cold
    metrics = map_overall_and_cold(recs, truth, cold_items=cold, k=12)
    assert metrics["map@12"] == pytest.approx(mean_average_precision_at_k(recs, truth, 12))
    assert metrics["n_users_cold"] == 1.0


def test_als_fit_recommend_when_implicit_available() -> None:
    pytest.importorskip("implicit")
    from src.models.matrix_factorization import ALSRecommender

    model = ALSRecommender(factors=8, iterations=2, regularization=0.1, alpha=10.0, random_state=0)
    model.fit(_toy_transactions())
    recs = model.recommend(["u1", "u_new"], k=2)
    assert len(recs["u1"]) == 2
    assert len(recs["u_new"]) == 2

    frame = _toy_transactions()
    frame["customer_id"] = pd.Categorical(frame["customer_id"], categories=["u1", "u2", "u3", "u_new"])
    cold = ALSRecommender(factors=8, iterations=2, regularization=0.1, alpha=10.0, random_state=0)
    cold.fit(frame)
    assert "u_new" not in cold._user_to_idx
    assert cold.recommend(["u_new"], k=2)["u_new"] == cold._popularity.recommend(["u_new"], k=2)["u_new"]
