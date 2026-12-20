"""Exact search when a query or a gallery image has several crops (RQ1 detector condition).

Section III.F: each detected garment box is a separate crop; the score of a
(query image, shop image) pair is the maximum cosine similarity over all crop pairs.
Shop images are then ranked by that score, so Recall@K keeps the same definition as
in the ground-truth-box condition (top K shop images, hit if any image of the item).

With one crop per image this reduces to plain exact inner-product search.
Only NumPy is needed, so it can be unit-tested anywhere.
"""

from __future__ import annotations

import numpy as np


def _group_starts(groups: np.ndarray) -> np.ndarray:
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.size == 0:
        raise ValueError("group ids must be a non-empty 1-D array")
    if np.any(np.diff(groups) < 0):
        raise ValueError("rows must be sorted by group id (crops of one image next to each other)")
    if groups[0] != 0 or np.any(np.diff(groups) > 1):
        raise ValueError("group ids must be 0..n-1 with no gaps")
    return np.flatnonzero(np.r_[True, np.diff(groups) != 0])


def max_pool_topk(
    query_vecs: np.ndarray,
    query_groups: np.ndarray,
    gallery_vecs: np.ndarray,
    gallery_groups: np.ndarray,
    k: int,
    *,
    chunk_images: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(scores, image_idx)`` of the top ``k`` gallery images per query image.

    ``query_groups[i]`` / ``gallery_groups[j]`` give the image index of each crop row;
    rows of one image must be contiguous and image ids must run 0..n-1. Vectors should
    be L2-normalised float32, so inner product = cosine similarity. Ties are broken by
    the lower gallery image index (stable sort), as in :func:`topk_inner_product`.
    """
    query_vecs = np.ascontiguousarray(query_vecs, dtype="float32")
    gallery_vecs = np.ascontiguousarray(gallery_vecs, dtype="float32")
    if query_vecs.ndim != 2 or gallery_vecs.ndim != 2 or query_vecs.shape[1] != gallery_vecs.shape[1]:
        raise ValueError("query and gallery vectors must be 2-D with the same dimension")
    if len(query_vecs) != len(query_groups) or len(gallery_vecs) != len(gallery_groups):
        raise ValueError("one group id per crop row is required")
    q_starts = _group_starts(query_groups)
    g_starts = _group_starts(gallery_groups)
    n_queries, n_gallery = len(q_starts), len(g_starts)
    k = min(k, n_gallery)

    q_bounds = np.r_[q_starts, len(query_vecs)]
    scores = np.empty((n_queries, k), dtype="float32")
    indices = np.empty((n_queries, k), dtype="int64")
    for first in range(0, n_queries, chunk_images):
        last = min(first + chunk_images, n_queries)
        rows = slice(q_bounds[first], q_bounds[last])
        sim = query_vecs[rows] @ gallery_vecs.T                      # (query crops, gallery crops)
        sim = np.maximum.reduceat(sim, g_starts, axis=1)              # max over each shop image's crops
        local_starts = q_starts[first:last] - q_bounds[first]
        sim = np.maximum.reduceat(sim, local_starts, axis=0)          # max over each query image's crops
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        part_scores = np.take_along_axis(sim, part, axis=1)
        # sort by score, then by image index, so ties are deterministic
        order = np.lexsort((part, -part_scores), axis=1)
        indices[first:last] = np.take_along_axis(part, order, axis=1)
        scores[first:last] = np.take_along_axis(part_scores, order, axis=1)
    return scores, indices
