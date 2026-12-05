"""Repurchase baseline: recent unique purchases, padded with popularity.

Unobserved pairs are unknown (MNAR); items never bought by the user are not
treated as negatives—only historical positives are preferred for re-ranking.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from src.models.base import Recommender
from src.models.popularity import PopularityRecommender


class RepurchaseRecommender(Recommender):
    name = "repurchase"

    def __init__(self, window_days: int = 7) -> None:
        self.window_days = window_days
        self._history: dict[Any, list[Any]] = {}
        self._popularity = PopularityRecommender(window_days=window_days)

    def fit(self, train: pd.DataFrame) -> RepurchaseRecommender:
        self._popularity.fit(train)
        self._history = {}
        if train.empty:
            return self

        ordered = train.sort_values("t_dat", ascending=False)
        for customer_id, group in ordered.groupby("customer_id", sort=False, observed=True):
            seen: set[Any] = set()
            items: list[Any] = []
            for article_id in group["article_id"]:
                if article_id in seen:
                    continue
                seen.add(article_id)
                items.append(article_id)
            self._history[customer_id] = items
        return self

    def recommend(self, user_ids: Sequence[Any], k: int = 12) -> dict[Any, list[Any]]:
        pop = self._popularity._top
        out: dict[Any, list[Any]] = {}
        for user_id in user_ids:
            chosen: list[Any] = []
            seen: set[Any] = set()
            for article_id in self._history.get(user_id, []):
                if article_id in seen:
                    continue
                chosen.append(article_id)
                seen.add(article_id)
                if len(chosen) >= k:
                    break
            if len(chosen) < k:
                for article_id in pop:
                    if article_id in seen:
                        continue
                    chosen.append(article_id)
                    seen.add(article_id)
                    if len(chosen) >= k:
                        break
            out[user_id] = chosen
        return out
