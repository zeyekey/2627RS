"""Synthetic checks for the DeepFashion annotation readers; no real images or labels."""

from __future__ import annotations

import pytest

from src.data.deepfashion import bbox_statistics, load_bboxes, load_eval_partition, split_statistics

PARTITION = """5
image_pair_name_1 image_pair_name_2 item_id evaluation_status
img/a/consumer_01.jpg img/a/shop_01.jpg id_1 train
img/a/consumer_02.jpg img/a/shop_01.jpg id_1 train
img/b/consumer_01.jpg img/b/shop_01.jpg id_2 test
img/b/consumer_01.jpg img/b/shop_02.jpg id_2 test
img/c/consumer_01.jpg img/c/shop_01.jpg id_3 val
"""

BBOX = """3
image_name clothes_type source_type x_1 y_1 x_2 y_2
img/a/shop_01.jpg 1 1 10 10 50 50
img/a/consumer_01.jpg 1 2 5 5 40 60
img/b/consumer_01.jpg 3 2 0 0 30 90
"""


def test_split_statistics_counts_and_item_level_gallery(tmp_path) -> None:
    path = tmp_path / "list_eval_partition.txt"
    path.write_text(PARTITION, encoding="utf-8")
    stats = split_statistics(load_eval_partition(path))
    assert stats["splits"]["train"] == {"pairs": 2, "consumer_images": 2, "shop_images": 1, "items": 1}
    assert stats["splits"]["test"] == {"pairs": 2, "consumer_images": 1, "shop_images": 2, "items": 1}
    assert stats["item_overlap"] == {"train_test": 0, "train_val": 0, "val_test": 0}
    # The single test item has two shop images: item-level hit and image-level recall differ.
    assert stats["test_items_by_shop_images"] == {"2": 1}


def test_bbox_statistics_by_source(tmp_path) -> None:
    path = tmp_path / "list_bbox_consumer2shop.txt"
    path.write_text(BBOX, encoding="utf-8")
    stats = bbox_statistics(load_bboxes(path))
    assert stats["images"] == 3
    assert stats["by_source"] == {"consumer": 2, "shop": 1}


def test_row_count_mismatch_is_rejected(tmp_path) -> None:
    path = tmp_path / "list_eval_partition.txt"
    path.write_text(PARTITION.replace("5\n", "6\n", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="header says 6"):
        load_eval_partition(path)
