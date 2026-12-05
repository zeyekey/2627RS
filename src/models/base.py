"""Shared recommender interface for H&M baselines.

Missing purchases are unknown, not negatives (implicit feedback / MNAR).
Models must not treat the absence of a transaction as a true negative label.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import pandas as pd


class Recommender(ABC):
    """Fit on a transaction frame; recommend top-k article ids per user."""

    name: str = "recommender"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> Recommender:
        """Learn from train transactions (columns: customer_id, article_id, t_dat)."""

    @abstractmethod
    def recommend(self, user_ids: Sequence[Any], k: int = 12) -> dict[Any, list[Any]]:
        """Return up to ``k`` article ids for each user (full-catalogue ranking intent)."""
