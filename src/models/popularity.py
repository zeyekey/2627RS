"""Global popularity baseline from the last N days of the fit window.

Unobserved pairs are unknown (MNAR); this model ignores personalization entirely.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from src.models.base import Recommender


class PopularityRecommender(Recommender):
    name = "popularity"

    def __init__(self, window_days: int = 7) -> None:
        self.window_days = window_days
        self._top: list[Any] = []

    def fit(self, train: pd.DataFrame) -> PopularityRecommender:
        if train.empty:
            self._top = []
            return self
        dates = pd.to_datetime(train["t_dat"])
        end = dates.max()
        start = end - pd.Timedelta(days=self.window_days - 1)
        recent = train.loc[dates >= start]
        if recent.empty:
            recent = train
        self._top = list(recent["article_id"].value_counts().index)
        return self

    def recommend(self, user_ids: Sequence[Any], k: int = 12) -> dict[Any, list[Any]]:
        items = self._top[:k]
        return {user_id: list(items) for user_id in user_ids}
