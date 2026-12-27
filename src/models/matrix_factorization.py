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
        num_threads: int = 0,
    ) -> None:
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        self.random_state = random_state
        self.popularity_window_days = popularity_window_days
        self.num_threads = num_threads
        self._model: Any | None = None
        self._user_items: sparse.csr_matrix | None = None
        self._user_to_idx: dict[Any, int] = {}
        self._idx_to_item: list[Any] = []
        self._popularity = PopularityRecommender(window_days=popularity_window_days)

    def _build_matrix(self, train: pd.DataFrame) -> sparse.csr_matrix:
        users = train["customer_id"].astype("category").cat.remove_unused_categories()
        items = train["article_id"].astype("category").cat.remove_unused_categories()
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
        # implicit >=0.5 fits user_items (users x items), not the transpose.
        model.fit(weighted.tocsr(), show_progress=False)
        self._model = model
        return self

    def recommend(
        self, user_ids: Sequence[Any], k: int = 12, *, exclude_history: bool = False
    ) -> dict[Any, list[Any]]:
        """Top-``k`` per user. ``exclude_history`` removes the user's fit-window purchases.

        The default keeps them (P4); the option serves the new-articles-only comparison.
        """
        fallback = self._popularity._top[:k]
        out: dict[Any, list[Any]] = {}
        if self._model is None or self._user_items is None or not self._idx_to_item:
            return {user_id: list(fallback) for user_id in user_ids}

        n_items = len(self._idx_to_item)
        known = [(uid, self._user_to_idx[uid]) for uid in user_ids if uid in self._user_to_idx]
        for user_id in user_ids:
            if user_id not in self._user_to_idx:
                out[user_id] = list(fallback)

        # Batch in chunks. implicit wants user_items.shape[0] == len(userid); use the
        # corresponding rows with the same global user indices into user_factors.
        chunk_size = 1024
        for start in range(0, len(known), chunk_size):
            batch = known[start : start + chunk_size]
            idxs = np.array([uidx for _, uidx in batch], dtype=np.int32)
            if idxs.size and int(idxs.max()) >= self._user_items.shape[0]:
                raise RuntimeError(
                    f"user index {int(idxs.max())} out of range for "
                    f"{self._user_items.shape[0]} fitted users"
                )
            # P4: allow previously purchased items in the ranking (repurchase is common on H&M).
            item_idxs, _scores = self._model.recommend(
                idxs,
                self._user_items[idxs],
                N=k,
                filter_already_liked_items=exclude_history,
            )

            item_idxs = np.asarray(item_idxs)
            if item_idxs.ndim == 1:
                item_idxs = item_idxs.reshape(1, -1)
            for (user_id, _), row in zip(batch, item_idxs, strict=True):
                recs = [
                    self._idx_to_item[int(i)]
                    for i in row
                    if 0 <= int(i) < n_items
                ]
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

    def score(self, user_ids: Sequence[Any], article_ids: Sequence[Any]) -> dict[Any, list[float]]:
        """Dot product of the fitted factors. Unknown users get the popularity fallback.

        An article that was never in the fit window has no factor and scores below
        every known article for that user. This does not remove already purchased
        articles; ``recommend`` keeps them too (P4).
        """
        ids = [int(article_id) for article_id in article_ids]
        if self._model is None or not self._idx_to_item:
            return self._popularity.score(user_ids, ids)
        columns = []
        item_pos = {int(item): index for index, item in enumerate(self._idx_to_item)}
        for article_id in ids:
            columns.append(item_pos.get(article_id, -1))
        item_factors = np.asarray(self._model.item_factors)
        user_factors = np.asarray(self._model.user_factors)
        out: dict[Any, list[float]] = {}
        for user_id in user_ids:
            user_index = self._user_to_idx.get(user_id)
            if user_index is None:
                out[user_id] = self._popularity.score([user_id], ids)[user_id]
                continue
            user_vector = user_factors[user_index]
            scores: list[float] = []
            for column in columns:
                if column < 0:
                    scores.append(-1e9)
                else:
                    scores.append(float(np.dot(user_vector, item_factors[column])))
            out[user_id] = scores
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
            num_threads=self.num_threads,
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
            num_threads=self.num_threads,
        )
