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

        ordered = train.sort_values("t_dat", ascending=False, kind="mergesort")
        deduped = ordered.drop_duplicates(["customer_id", "article_id"], keep="first")
        grouped = deduped.groupby("customer_id", sort=False, observed=True)["article_id"]
        self._history = {
            customer_id: [int(article_id) for article_id in articles]
            for customer_id, articles in grouped
        }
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

    def score(self, user_ids: Sequence[Any], article_ids: Sequence[Any]) -> dict[Any, list[float]]:
        """History outranks the popularity pad. The most recent purchase scores highest.

        A user with no fit-window history receives the popularity counts.
        """
        ids = [int(article_id) for article_id in article_ids]
        ceiling = max(self._popularity._counts.values(), default=0) + 1
        out: dict[Any, list[float]] = {}
        for user_id in user_ids:
            history = [int(article_id) for article_id in self._history.get(user_id, [])]
            rank = {article_id: index for index, article_id in enumerate(history)}
            scores: list[float] = []
            for article_id in ids:
                if article_id in rank:
                    scores.append(float(ceiling + len(rank) - rank[article_id]))
                else:
                    scores.append(float(self._popularity._counts.get(article_id, 0)))
            out[user_id] = scores
        return out
