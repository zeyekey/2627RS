"""VBPR: BPR with a frozen visual feature and a learned projection.

The score of user ``u`` and item ``i`` is

    u_u · v_i + p_u · (E f_i)

where ``f_i`` is the frozen FashionCLIP vector (the zero vector when the
catalogue has no image). Unobserved items are sampled only as ranking foils.
That sample is not a label that the user dislikes the item (implicit feedback
under MNAR).

Previously purchased items stay in the ranking, matching protocol P4.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.models.base import Recommender
from src.models.popularity import PopularityRecommender
from src.models.visual import VisualFeatures


def _cuda_torch() -> Any | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch


def _count_scale_np(index: np.ndarray) -> np.ndarray:
    """1 / (times this row appears in the batch), per sample."""
    _unique, inverse, counts = np.unique(index, return_inverse=True, return_counts=True)
    return (1.0 / counts[inverse]).astype(np.float32)


def _count_scale_torch(torch: Any, index: Any) -> Any:
    _unique, inverse, counts = torch.unique(index, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse].to(torch.float32)


class VBPRRecommender(Recommender):
    name = "vbpr"

    def __init__(
        self,
        *,
        factors: int = 32,
        visual_rank: int = 32,
        lr: float = 0.01,
        regularization: float = 0.01,
        iterations: int = 50,
        random_state: int = 42,
        popularity_window_days: int = 7,
        batch_size: int = 4096,
        projection_update: str = "mean",
        projection_lr: float = 0.001,
        train_negatives: bool = False,
    ) -> None:
        """``projection_update`` selects how the shared visual projection E learns.

        "mean" is the v1.0 rule: E moves by the batch mean while the factor rows
        take full steps, so weight decay outweighs its gradient and E shrinks to
        about zero. "adam" gives E its own Adam step (``projection_lr``), GPU only.
        ``train_negatives`` samples foils only from articles bought in the fit
        window; an article without any purchase is then never trained as a foil.
        """
        if projection_update not in {"mean", "adam"}:
            raise ValueError(f"unknown projection_update: {projection_update}")
        self.projection_update = projection_update
        self.projection_lr = projection_lr
        self.train_negatives = train_negatives
        self._n_foils = 0
        # Optional: ``on_checkpoint(epoch)`` runs after each epoch listed in ``checkpoints`` (GPU fits).
        self.checkpoints: frozenset[int] = frozenset()
        self.on_checkpoint: Any | None = None
        self.factors = factors
        self.visual_rank = visual_rank
        self.lr = lr
        self.regularization = regularization
        self.iterations = iterations
        self.random_state = random_state
        self.batch_size = batch_size
        self._popularity = PopularityRecommender(window_days=popularity_window_days)
        self._visual: VisualFeatures | None = None
        self._user_to_idx: dict[Any, int] = {}
        self._idx_to_item: list[Any] = []
        self._item_to_idx: dict[int, int] = {}
        self._user_factors: np.ndarray | None = None
        self._item_factors: np.ndarray | None = None
        self._user_visual: np.ndarray | None = None
        self._projection: np.ndarray | None = None
        self._features: np.ndarray | None = None
        self._gpu_pack: dict[str, Any] | None = None

    def set_visual(self, visual: VisualFeatures) -> None:
        self._visual = visual

    def fit(self, train: pd.DataFrame) -> VBPRRecommender:
        self._popularity.fit(train)
        if self._visual is None:
            raise RuntimeError("VBPR needs set_visual(...) before fit")
        if train.empty:
            self._clear_factors()
            return self

        visual_dim = int(self._visual.vectors.shape[1])
        users = train["customer_id"].astype("category").cat.remove_unused_categories()
        self._user_to_idx = {user: int(i) for i, user in enumerate(users.cat.categories)}
        train_items = [
            int(item)
            for item in train["article_id"].astype("category").cat.remove_unused_categories().cat.categories
        ]
        seen = set(train_items)
        extra = sorted(int(item) for item in self._visual.article_ids if int(item) not in seen)
        self._idx_to_item = train_items + extra
        self._item_to_idx = {item: i for i, item in enumerate(self._idx_to_item)}
        self._n_foils = len(train_items) if self.train_negatives else len(self._idx_to_item)

        user_index = users.cat.codes.to_numpy(dtype=np.int32)
        item_index = train["article_id"].map(self._item_to_idx).to_numpy(dtype=np.int32)
        n_users = len(self._user_to_idx)
        n_items = len(self._idx_to_item)

        features = np.zeros((n_items, visual_dim), dtype=np.float32)
        columns = np.fromiter(
            (self._item_to_idx.get(int(article), -1) for article in self._visual.article_ids),
            dtype=np.int32,
            count=len(self._visual.article_ids),
        )
        present = columns >= 0
        features[columns[present]] = self._visual.vectors[present]

        rng = np.random.default_rng(self.random_state)
        scale = 0.01
        bundle = {
            "features": features,
            "user_factors": rng.normal(0.0, scale, size=(n_users, self.factors)).astype(np.float32),
            "item_factors": rng.normal(0.0, scale, size=(n_items, self.factors)).astype(np.float32),
            "user_visual": rng.normal(0.0, scale, size=(n_users, self.visual_rank)).astype(np.float32),
            "projection": rng.normal(0.0, scale, size=(self.visual_rank, visual_dim)).astype(np.float32),
        }
        del features
        user_factors, item_factors, user_visual, projection, kept_features = self._fit_epochs(
            user_index,
            item_index,
            n_items,
            rng,
            bundle,
        )
        if (
            not np.isfinite(user_factors).all()
            or not np.isfinite(item_factors).all()
            or not np.isfinite(user_visual).all()
            or not np.isfinite(projection).all()
        ):
            # Mini-batch BPR can diverge on the full H&M matrix; keep the
            # popularity fallback so the validation campaign can continue.
            print("    VBPR factors diverged; falling back to popularity", flush=True)
            self._clear_factors()
            return self

        self._user_factors = user_factors
        self._item_factors = item_factors
        self._user_visual = user_visual
        self._projection = projection
        self._features = kept_features
        return self

    def _fit_epochs(
        self,
        user_index: np.ndarray,
        item_index: np.ndarray,
        n_items: int,
        rng: np.random.Generator,
        bundle: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._release_gpu()
        torch = _cuda_torch()
        if torch is not None:
            return self._fit_epochs_cuda(torch, user_index, item_index, self._n_foils, bundle)
        if self.projection_update != "mean":
            raise RuntimeError('projection_update="adam" needs a CUDA GPU')
        features = bundle.pop("features")
        trained = self._fit_epochs_numpy(
            user_index,
            item_index,
            self._n_foils,
            features,
            rng,
            bundle.pop("user_factors"),
            bundle.pop("item_factors"),
            bundle.pop("user_visual"),
            bundle.pop("projection"),
        )
        return (*trained, features)

    def _fit_epochs_numpy(
        self,
        user_index: np.ndarray,
        item_index: np.ndarray,
        n_items: int,
        features: np.ndarray,
        rng: np.random.Generator,
        user_factors: np.ndarray,
        item_factors: np.ndarray,
        user_visual: np.ndarray,
        projection: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_pos = len(user_index)
        batch_size = max(1, self.batch_size)
        lr = float(self.lr)
        reg = float(self.regularization)
        for _epoch in range(self.iterations):
            order = rng.permutation(n_pos)
            for start in range(0, n_pos, batch_size):
                chosen = order[start : start + batch_size]
                users_b = user_index[chosen]
                pos = item_index[chosen]
                neg = rng.integers(0, n_items, size=len(chosen), dtype=np.int32)
                clash = neg == pos
                if clash.any():
                    neg = neg.copy()
                    neg[clash] = rng.integers(0, n_items, size=int(clash.sum()), dtype=np.int32)

                su = user_factors[users_b]
                pu = user_visual[users_b]
                vi = item_factors[pos]
                vj = item_factors[neg]
                f_i = features[pos]
                f_j = features[neg]
                vis_i = f_i @ projection.T
                vis_j = f_j @ projection.T
                xu = np.sum(su * vi, axis=1) + np.sum(pu * vis_i, axis=1)
                xu -= np.sum(su * vj, axis=1) + np.sum(pu * vis_j, axis=1)
                z = (1.0 / (1.0 + np.exp(np.clip(xu, -40.0, 40.0)))).astype(np.float32)
                # Each row moves by the mean of its own contributions in the batch.
                # lr is then a per-row BPR rate: a row seen once gets a full step,
                # a popular item seen k times gets the average (stable, not k times larger).
                u_inv = _count_scale_np(users_b)
                i_idx = np.concatenate([pos, neg])
                i_inv = _count_scale_np(i_idx)
                step = (lr * z)[:, None]
                np.add.at(user_factors, users_b, u_inv[:, None] * (step * (vi - vj) - (lr * reg) * su))
                item_up = np.concatenate(
                    [step * su - (lr * reg) * vi, (-step) * su - (lr * reg) * vj], axis=0
                )
                np.add.at(item_factors, i_idx, i_inv[:, None] * item_up)
                np.add.at(
                    user_visual,
                    users_b,
                    u_inv[:, None] * (step * (vis_i - vis_j) - (lr * reg) * pu),
                )
                inv_b = np.float32(1.0 / float(len(chosen)))
                weighted = np.ascontiguousarray(pu * z[:, None])
                delta = np.matmul(np.ascontiguousarray(weighted.T), f_i - f_j) * inv_b
                projection += lr * (delta - reg * projection)
        self._gpu_pack = None
        return user_factors, item_factors, user_visual, projection

    def _fit_epochs_cuda(
        self,
        torch: Any,
        user_index: np.ndarray,
        item_index: np.ndarray,
        n_items: int,
        bundle: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Same BPR step as the NumPy loop, on the GPU.

        Positives are still one full pass per iteration. Updates are means over
        the batch so the grid learning rates stay per-sample BPR rates. CPU
        copies of the factors are dropped after the GPU copy.
        """
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda")
        user_factors_t = torch.as_tensor(bundle.pop("user_factors"), device=device)
        item_factors_t = torch.as_tensor(bundle.pop("item_factors"), device=device)
        user_visual_t = torch.as_tensor(bundle.pop("user_visual"), device=device)
        projection_t = torch.as_tensor(bundle.pop("projection"), device=device)
        features_t = torch.as_tensor(bundle.pop("features"), device=device)
        generator = torch.Generator(device=device)
        generator.manual_seed(int(self.random_state))
        torch.manual_seed(int(self.random_state))

        n_pos = int(user_index.shape[0])
        batch_size = max(1, self.batch_size)
        lr = float(self.lr)
        reg = float(self.regularization)
        user_index_cpu = np.ascontiguousarray(user_index, dtype=np.int64)
        item_index_cpu = np.ascontiguousarray(item_index, dtype=np.int64)
        adam = self.projection_update == "adam"
        if adam:
            # The index arrays fit on the GPU (8 bytes per purchase); batches need no copies.
            users_all = torch.as_tensor(np.array(user_index, dtype=np.int32), device=device)
            items_all = torch.as_tensor(np.array(item_index, dtype=np.int32), device=device)
            moment1 = torch.zeros_like(projection_t)
            moment2 = torch.zeros_like(projection_t)
            plr = float(self.projection_lr)
            tick = 0
        started = time.perf_counter()
        report = n_pos >= 1_000_000
        if report:
            print(f"    VBPR on {torch.cuda.get_device_name(0)}", flush=True)
        diverged = False
        for epoch in range(self.iterations):
            if adam:
                order_t = torch.randperm(n_pos, device=device, generator=generator, dtype=torch.int32)
            else:
                order = torch.randperm(n_pos).numpy()
            for start in range(0, n_pos, batch_size):
                if adam:
                    chosen = order_t[start : start + batch_size]
                    users_b = users_all[chosen].long()
                    pos = items_all[chosen].long()
                else:
                    chosen = order[start : start + batch_size]
                    users_b = torch.from_numpy(user_index_cpu[chosen]).to(device)
                    pos = torch.from_numpy(item_index_cpu[chosen]).to(device)
                neg = torch.randint(0, n_items, (chosen.shape[0],), device=device, generator=generator)
                redraw = torch.randint(0, n_items, (chosen.shape[0],), device=device, generator=generator)
                neg = torch.where(neg == pos, redraw, neg)

                su = user_factors_t[users_b]
                pu = user_visual_t[users_b]
                vi = item_factors_t[pos]
                vj = item_factors_t[neg]
                f_i = features_t[pos]
                f_j = features_t[neg]
                vis_i = f_i @ projection_t.T
                vis_j = f_j @ projection_t.T
                xu = (su * vi).sum(1) + (pu * vis_i).sum(1)
                xu = xu - (su * vj).sum(1) - (pu * vis_j).sum(1)
                z = 1.0 / (1.0 + torch.exp(xu.clamp(-40.0, 40.0)))
                # Each row moves by the mean of its own contributions in the batch.
                u_inv = _count_scale_torch(torch, users_b)
                i_idx = torch.cat([pos, neg])
                i_inv = _count_scale_torch(torch, i_idx)
                inv_b = 1.0 / float(chosen.shape[0])
                step = (lr * z).unsqueeze(1)
                user_factors_t.index_add_(
                    0, users_b, u_inv.unsqueeze(1) * (step * (vi - vj) - (lr * reg) * su)
                )
                item_up = torch.cat(
                    [step * su - (lr * reg) * vi, (-step) * su - (lr * reg) * vj], dim=0
                )
                item_factors_t.index_add_(0, i_idx, i_inv.unsqueeze(1) * item_up)
                user_visual_t.index_add_(
                    0,
                    users_b,
                    u_inv.unsqueeze(1) * (step * (vis_i - vis_j) - (lr * reg) * pu),
                )
                delta = ((pu * z.unsqueeze(1)).T @ (f_i - f_j)) * inv_b
                if adam:
                    tick += 1
                    moment1.mul_(0.9).add_(delta, alpha=0.1)
                    moment2.mul_(0.999).addcmul_(delta, delta, value=0.001)
                    direction = (moment1 / (1.0 - 0.9**tick)) / (
                        (moment2 / (1.0 - 0.999**tick)).sqrt() + 1e-8
                    )
                    projection_t.add_(plr * (direction - reg * projection_t))
                else:
                    projection_t.add_(lr * (delta - reg * projection_t))
            if report and (epoch < 2 or (epoch + 1) % 5 == 0 or epoch + 1 == self.iterations):
                print(
                    f"    epoch {epoch + 1}/{self.iterations} {time.perf_counter() - started:.0f}s",
                    flush=True,
                )
            if self.on_checkpoint is not None and epoch + 1 in self.checkpoints:
                self._gpu_pack = {
                    "torch": torch,
                    "user_factors": user_factors_t,
                    "item_factors": item_factors_t,
                    "user_visual": user_visual_t,
                    "projection": projection_t,
                    "features": features_t,
                }
                self.on_checkpoint(epoch + 1)
            if (epoch + 1) % 5 == 0 or epoch + 1 == self.iterations:
                torch.cuda.synchronize()
                if not bool(torch.isfinite(user_factors_t).all() and torch.isfinite(projection_t).all()):
                    diverged = True
                    break
                if report and (epoch + 1) % 20 == 0:
                    torch.cuda.empty_cache()

        if diverged:
            self._gpu_pack = None
            bad = np.array([[np.nan]], dtype=np.float32)
            return bad, bad, bad, bad, features_t.detach().cpu().numpy()

        self._gpu_pack = {
            "torch": torch,
            "user_factors": user_factors_t,
            "item_factors": item_factors_t,
            "user_visual": user_visual_t,
            "projection": projection_t,
            "features": features_t,
        }
        return (
            user_factors_t.detach().cpu().numpy(),
            item_factors_t.detach().cpu().numpy(),
            user_visual_t.detach().cpu().numpy(),
            projection_t.detach().cpu().numpy(),
            features_t.detach().cpu().numpy(),
        )

    def _release_gpu(self) -> None:
        pack = self._gpu_pack
        self._gpu_pack = None
        if not pack:
            return
        torch = pack["torch"]
        del pack
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _clear_factors(self) -> None:
        self._release_gpu()
        self._user_to_idx = {}
        self._idx_to_item = []
        self._item_to_idx = {}
        self._user_factors = None
        self._item_factors = None
        self._user_visual = None
        self._projection = None
        self._features = None

    def _personal_matrix(self, user_indexes: np.ndarray) -> np.ndarray:
        assert self._user_factors is not None
        assert self._item_factors is not None
        assert self._user_visual is not None
        assert self._projection is not None
        assert self._features is not None
        visual_items = self._features @ self._projection.T
        return (
            self._user_factors[user_indexes] @ self._item_factors.T
            + self._user_visual[user_indexes] @ visual_items.T
        )

    def recommend(
        self,
        user_ids: Sequence[Any],
        k: int = 12,
        *,
        exclude: Mapping[Any, Iterable[int]] | None = None,
        keep_gpu: bool = False,
    ) -> dict[Any, list[Any]]:
        """Top-``k`` per user. ``exclude`` removes the given articles per user.

        The default keeps earlier purchases (P4); ``exclude`` exists for the
        repeat-purchase ablation. ``keep_gpu`` leaves the GPU copy for a second call.
        """
        fallback = self._popularity._top[:k]
        if self._user_factors is None or not self._idx_to_item:
            return {user_id: list(fallback) for user_id in user_ids}
        excluded = self._excluded_columns(exclude)
        if self._gpu_pack is not None:
            try:
                return self._recommend_cuda(user_ids, k, fallback, excluded)
            finally:
                if not keep_gpu:
                    self._release_gpu()

        n_items = len(self._idx_to_item)
        take = min(k, n_items)
        out: dict[Any, list[Any]] = {}
        known = [(uid, self._user_to_idx[uid]) for uid in user_ids if uid in self._user_to_idx]
        for user_id in user_ids:
            if user_id not in self._user_to_idx:
                out[user_id] = list(fallback)

        chunk = 256
        for start in range(0, len(known), chunk):
            batch = known[start : start + chunk]
            indexes = np.array([idx for _, idx in batch], dtype=np.int32)
            scores = self._personal_matrix(indexes)
            for row, (user_id, _) in enumerate(batch):
                cols = excluded.get(user_id)
                if cols is not None:
                    scores[row, cols] = -np.inf
            if take == n_items:
                chosen = np.argsort(-scores, axis=1)
            else:
                part = np.argpartition(-scores, take - 1, axis=1)[:, :take]
                order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
                chosen = np.take_along_axis(part, order, axis=1)
            for (user_id, _), row in zip(batch, chosen, strict=True):
                out[user_id] = self._finish(row, k, fallback, excluded.get(user_id))
        return out

    def _excluded_columns(self, exclude: Mapping[Any, Iterable[int]] | None) -> dict[Any, np.ndarray]:
        if not exclude:
            return {}
        out: dict[Any, np.ndarray] = {}
        for user_id, items in exclude.items():
            if user_id not in self._user_to_idx:
                continue
            cols = [self._item_to_idx[int(item)] for item in items if int(item) in self._item_to_idx]
            if cols:
                out[user_id] = np.asarray(sorted(set(cols)), dtype=np.int64)
        return out

    def _recommend_cuda(
        self,
        user_ids: Sequence[Any],
        k: int,
        fallback: Sequence[Any],
        excluded: Mapping[Any, np.ndarray] | None = None,
    ) -> dict[Any, list[Any]]:
        excluded = excluded or {}
        pack = self._gpu_pack
        assert pack is not None
        torch = pack["torch"]
        device = pack["user_factors"].device
        n_items = int(pack["item_factors"].shape[0])
        take = min(k, n_items)
        out: dict[Any, list[Any]] = {}
        known = [(uid, self._user_to_idx[uid]) for uid in user_ids if uid in self._user_to_idx]
        for user_id in user_ids:
            if user_id not in self._user_to_idx:
                out[user_id] = list(fallback)
        visual_items = pack["features"] @ pack["projection"].T
        for start in range(0, len(known), 128):
            batch = known[start : start + 128]
            indexes = torch.tensor([idx for _, idx in batch], device=device, dtype=torch.long)
            scores = pack["user_factors"][indexes] @ pack["item_factors"].T
            scores = scores + pack["user_visual"][indexes] @ visual_items.T
            for row, (user_id, _) in enumerate(batch):
                cols = excluded.get(user_id)
                if cols is not None:
                    scores[row, torch.from_numpy(cols).to(device)] = float("-inf")
            chosen = torch.topk(scores, take, dim=1).indices.cpu().numpy()
            for (user_id, _), row in zip(batch, chosen, strict=True):
                out[user_id] = self._finish(row, k, fallback, excluded.get(user_id))
        return out

    def _finish(
        self,
        row: np.ndarray,
        k: int,
        fallback: Sequence[Any],
        banned_cols: np.ndarray | None,
    ) -> list[Any]:
        banned = set() if banned_cols is None else {int(col) for col in banned_cols}
        recs = [self._idx_to_item[int(col)] for col in row if int(col) not in banned][:k]
        if len(recs) < k:
            seen = set(recs) | {self._idx_to_item[col] for col in banned}
            for article_id in fallback:
                if int(article_id) in seen:
                    continue
                recs.append(int(article_id))
                if len(recs) >= k:
                    break
        return recs[:k]

    def score(self, user_ids: Sequence[Any], article_ids: Sequence[Any]) -> dict[Any, list[float]]:
        ids = [int(article_id) for article_id in article_ids]
        if self._user_factors is None or self._item_factors is None:
            return self._popularity.score(user_ids, ids)
        cols = [self._item_to_idx.get(article_id, -1) for article_id in ids]
        known_users = [uid for uid in user_ids if uid in self._user_to_idx]
        out: dict[Any, list[float]] = {}
        for user_id in user_ids:
            if user_id not in self._user_to_idx:
                out[user_id] = self._popularity.score([user_id], ids)[user_id]
        if not known_users:
            return out
        indexes = np.array([self._user_to_idx[uid] for uid in known_users], dtype=np.int32)
        full = self._personal_matrix(indexes)
        for row, user_id in enumerate(known_users):
            scores: list[float] = []
            for col in cols:
                if col < 0:
                    scores.append(-1e9)
                else:
                    scores.append(float(full[row, col]))
            out[user_id] = scores
        return out
