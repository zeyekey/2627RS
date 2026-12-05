"""ALS and BPR baselines via the ``implicit`` library.

Unobserved user–item pairs are unknown, not negatives (implicit feedback / MNAR).
``implicit`` models positive interactions with confidence or pairwise ranking over
unobserved samples without asserting that unobserved means disliked.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from src.models.base import Recommender
from src.models.popularity import PopularityRecommender


def _require_implicit():
    try:
        import implicit  # noqa: F401
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError(
            "The 'implicit' package is required for ALS/BPR. "
            "Install with: pip install implicit"
        ) from exc


class _ImplicitRecommender(Recommender):
    """Shared user–item matrix plumbing for ALS and BPR."""

    def __init__(
        self,
        *,
        factors: int = 64,
        regularization: float = 0.01,
        iterations: int = 15,
        alpha: float = 40.0,
        random_state: int = 42,
        popularity_window_days: int = 7,
    ) -> None:
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        self.random_state = random_state
        self.popularity_window_days = popularity_window_days
        self._model: Any | None = None
        self._user_items: sparse.csr_matrix | None = None
        self._user_to_idx: dict[Any, int] = {}
        self._idx_to_item: list[Any] = []
        self._popularity = PopularityRecommender(window_days=popularity_window_days)

    def _build_matrix(self, train: pd.DataFrame) -> sparse.csr_matrix:
        users = train["customer_id"].astype("category")
        items = train["article_id"].astype("category")
        self._user_to_idx = {user: int(i) for i, user in enumerate(users.cat.categories)}
        self._idx_to_item = list(items.cat.categories)
        rows = users.cat.codes.to_numpy()
        cols = items.cat.codes.to_numpy()
        # Counts as confidence; absence remains unobserved (MNAR), not a zero-label.
        data = np.ones(len(train), dtype=np.float32)
        matrix = sparse.coo_matrix(
            (data, (rows, cols)),
            shape=(len(users.cat.categories), len(items.cat.categories)),
        ).tocsr()
        matrix.sum_duplicates()
        return matrix

    def _make_model(self) -> Any:
        raise NotImplementedError

    def fit(self, train: pd.DataFrame) -> _ImplicitRecommender:
        _require_implicit()
        self._popularity.fit(train)
        if train.empty:
            self._model = None
            self._user_items = None
            self._user_to_idx = {}
            self._idx_to_item = []
            return self

        user_items = self._build_matrix(train)
        # Confidence weighting for ALS; BPR uses the binary pattern of interactions.
        weighted = user_items.copy()
        weighted.data = 1.0 + self.alpha * weighted.data
        self._user_items = user_items
        model = self._make_model()
        # implicit expects item-user CSR for fit (transpose may yield CSC)
        model.fit(weighted.T.tocsr(), show_progress=False)
        self._model = model
        return self

    def recommend(self, user_ids: Sequence[Any], k: int = 12) -> dict[Any, list[Any]]:
        fallback = self._popularity._top[:k]
        out: dict[Any, list[Any]] = {}
        if self._model is None or self._user_items is None or not self._idx_to_item:
            return {user_id: list(fallback) for user_id in user_ids}

        known_users = [uid for uid in user_ids if uid in self._user_to_idx]
        unknown_users = [uid for uid in user_ids if uid not in self._user_to_idx]
        for user_id in unknown_users:
            out[user_id] = list(fallback)

        if not known_users:
            return out

        idxs = np.array([self._user_to_idx[uid] for uid in known_users], dtype=np.int32)
        # Filter already-seen items; ranking is over the catalogue latent space.
        ids, _scores = self._model.recommend(
            idxs,
            self._user_items[idxs],
            N=k,
            filter_already_liked_items=True,
        )
        ids = np.asarray(ids)
        if ids.ndim == 1:
            ids = ids.reshape(1, -1)
        for user_id, item_idxs in zip(known_users, ids, strict=True):
            recs = [self._idx_to_item[int(i)] for i in item_idxs if int(i) >= 0]
            if len(recs) < k:
                seen = set(recs)
                for article_id in fallback:
                    if article_id in seen:
                        continue
                    recs.append(article_id)
                    if len(recs) >= k:
                        break
            out[user_id] = recs[:k]
        return out


class ALSRecommender(_ImplicitRecommender):
    name = "als"

    def _make_model(self) -> Any:
        from implicit.als import AlternatingLeastSquares

        return AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
        )


class BPRRecommender(_ImplicitRecommender):
    name = "bpr"

    def _make_model(self) -> Any:
        from implicit.bpr import BayesianPersonalizedRanking

        return BayesianPersonalizedRanking(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
        )
