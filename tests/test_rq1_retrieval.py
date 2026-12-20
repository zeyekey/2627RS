"""RQ1 helpers: query/gallery tables, cropping, exact search, item-level Recall@K.

These tests use synthetic data only and need neither torch nor FAISS.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.eval.retrieval_metrics import first_hit_rank, item_recall_at_k
from src.retrieval.deepfashion_rq1 import build_test_tables, crop_box
from src.retrieval.search import topk_inner_product


def _pairs() -> pd.DataFrame:
    rows = [
        ("img/a/id_1/comsumer_01.jpg", "img/a/id_1/shop_01.jpg", "id_1", "test"),
        ("img/a/id_1/comsumer_01.jpg", "img/a/id_1/shop_02.jpg", "id_1", "test"),
        ("img/a/id_1/comsumer_02.jpg", "img/a/id_1/shop_01.jpg", "id_1", "test"),
        ("img/b/id_2/comsumer_01.jpg", "img/b/id_2/shop_01.jpg", "id_2", "test"),
        ("img/c/id_3/comsumer_01.jpg", "img/c/id_3/shop_01.jpg", "id_3", "train"),
    ]
    return pd.DataFrame(rows, columns=["consumer_image", "shop_image", "item_id", "split"])


def _boxes(names: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [(n, 1, 2 if "comsumer" in n else 1, 1, 2, 30, 40) for n in names],
        columns=["image_name", "clothes_type", "source_type", "x_1", "y_1", "x_2", "y_2"],
    )


def test_build_test_tables_uses_test_split_only() -> None:
    pairs = _pairs()
    names = sorted(set(pairs["consumer_image"]) | set(pairs["shop_image"]))
    queries, gallery = build_test_tables(pairs, _boxes(names))
    assert queries["image_name"].tolist() == [
        "img/a/id_1/comsumer_01.jpg",
        "img/a/id_1/comsumer_02.jpg",
        "img/b/id_2/comsumer_01.jpg",
    ]
    assert gallery["image_name"].tolist() == [
        "img/a/id_1/shop_01.jpg",
        "img/a/id_1/shop_02.jpg",
        "img/b/id_2/shop_01.jpg",
    ]
    assert set(gallery["item_id"]) == {"id_1", "id_2"}
    assert queries[["x_1", "y_1", "x_2", "y_2"]].iloc[0].tolist() == [1, 2, 30, 40]


def test_build_test_tables_rejects_missing_boxes() -> None:
    pairs = _pairs()
    with pytest.raises(ValueError, match="no ground-truth box"):
        build_test_tables(pairs, _boxes(["img/a/id_1/comsumer_01.jpg"]))


def test_crop_box_clamps_to_image_and_falls_back_when_empty() -> None:
    image = Image.new("RGB", (100, 80))
    assert crop_box(image, (10, 5, 50, 60)).size == (40, 55)
    assert crop_box(image, (-10, -10, 500, 500)).size == (100, 80)
    assert crop_box(image, (60, 60, 60, 70)).size == (100, 80)


def test_item_recall_counts_any_shop_image_of_the_item() -> None:
    ranked = np.array([["id_2", "id_1", "id_1"], ["id_3", "id_3", "id_4"], ["id_5", "id_5", "id_5"]])
    query_items = np.array(["id_1", "id_4", "id_9"])
    assert first_hit_rank(ranked, query_items).tolist() == [1, 2, float("inf")]
    assert item_recall_at_k(ranked, query_items, [1, 2, 3]) == {1: 0.0, 2: 1 / 3, 3: 2 / 3}
    with pytest.raises(ValueError):
        item_recall_at_k(ranked, query_items, [5])


def test_numpy_search_matches_brute_force() -> None:
    rng = np.random.default_rng(42)
    gallery = rng.normal(size=(50, 8)).astype("float32")
    queries = rng.normal(size=(7, 8)).astype("float32")
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    scores, idx, backend = topk_inner_product(gallery, queries, 5, use_faiss=False, chunk=3)
    expected = np.argsort(-(queries @ gallery.T), axis=1)[:, :5]
    assert backend == "numpy-exact"
    assert (idx == expected).all()
    assert np.all(np.diff(scores, axis=1) <= 1e-6)
