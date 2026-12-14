"""Exact inner-product search (cosine similarity on L2-normalised vectors).

Uses FAISS ``IndexFlatIP`` (exact, no approximation; Section III.E, P10) when FAISS is
installed, otherwise an equivalent NumPy implementation (used by the unit tests).
"""

from __future__ import annotations

import numpy as np


def topk_inner_product(
    gallery: np.ndarray, queries: np.ndarray, k: int, *, use_faiss: bool = True, chunk: int = 4096
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return ``(scores, indices, backend)`` of the top ``k`` gallery rows per query.

    ``gallery`` is ``(n_gallery, d)`` and ``queries`` is ``(n_queries, d)``; both should
    already be L2-normalised float32. Rows of the outputs are sorted by descending score.
    """
    gallery = np.ascontiguousarray(gallery, dtype="float32")
    queries = np.ascontiguousarray(queries, dtype="float32")
    if gallery.ndim != 2 or queries.ndim != 2 or gallery.shape[1] != queries.shape[1]:
        raise ValueError("gallery and queries must be 2-D with the same dimension")
    k = min(k, gallery.shape[0])

    if use_faiss:
        try:
            import faiss  # type: ignore
        except ImportError:
            faiss = None
        if faiss is not None:
            index = faiss.IndexFlatIP(gallery.shape[1])
            index.add(gallery)
            scores, indices = index.search(queries, k)
            return scores, indices, f"faiss-{faiss.__version__}-IndexFlatIP"

    scores = np.empty((queries.shape[0], k), dtype="float32")
    indices = np.empty((queries.shape[0], k), dtype="int64")
    for start in range(0, queries.shape[0], chunk):
        sim = queries[start : start + chunk] @ gallery.T
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        part_scores = np.take_along_axis(sim, part, axis=1)
        order = np.argsort(-part_scores, axis=1, kind="stable")
        indices[start : start + chunk] = np.take_along_axis(part, order, axis=1)
        scores[start : start + chunk] = np.take_along_axis(part_scores, order, axis=1)
    return scores, indices, "numpy-exact"
