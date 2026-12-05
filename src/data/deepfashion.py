"""Readers for the DeepFashion Consumer-to-Shop Clothes Retrieval benchmark (RQ1).

Only the plain-text annotation files are read here. Images (``Img/img.zip``) are
password protected and must be obtained through the official DeepFashion release
agreement; never commit the images, the annotation files or the zip password.

Expected layout under ``data_dir`` (as unpacked from the official Google Drive)::

    Eval/list_eval_partition.txt
    Anno/list_bbox_consumer2shop.txt
    Anno/list_item_consumer2shop.txt   (optional)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

SPLITS = ("train", "val", "test")


def _read_listing(path: str | Path) -> tuple[int, list[str], list[list[str]]]:
    """Read a DeepFashion list file: row 1 = count, row 2 = column names, rest = rows."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path}: expected a count line and a header line")
    declared = int(lines[0].strip())
    header = lines[1].split()
    rows = [line.split() for line in lines[2:] if line.strip()]
    if len(rows) != declared:
        raise ValueError(f"{path}: header says {declared} rows, found {len(rows)}")
    bad = [i for i, row in enumerate(rows) if len(row) != len(header)]
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows do not have {len(header)} fields (first at row {bad[0] + 3})")
    return declared, header, rows


def load_eval_partition(path: str | Path) -> pd.DataFrame:
    """Return consumer/shop image pairs with their item id and split.

    Columns: ``consumer_image``, ``shop_image``, ``item_id``, ``split``.
    """
    _, header, rows = _read_listing(path)
    expected = ["image_pair_name_1", "image_pair_name_2", "item_id", "evaluation_status"]
    if header != expected:
        raise ValueError(f"unexpected header in {path}: {header}")
    frame = pd.DataFrame(rows, columns=["consumer_image", "shop_image", "item_id", "split"])
    unknown = set(frame["split"]) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown split labels in {path}: {sorted(unknown)}")
    return frame


def load_bboxes(path: str | Path) -> pd.DataFrame:
    """Return one ground-truth box per image.

    ``source_type`` is 1 for shop images and 2 for consumer images; ``clothes_type``
    is 1 upper-body, 2 lower-body, 3 full-body (see the benchmark README).
    """
    _, header, rows = _read_listing(path)
    expected = ["image_name", "clothes_type", "source_type", "x_1", "y_1", "x_2", "y_2"]
    if header != expected:
        raise ValueError(f"unexpected header in {path}: {header}")
    frame = pd.DataFrame(rows, columns=header)
    for column in expected[1:]:
        frame[column] = frame[column].astype("int32")
    return frame


def split_statistics(pairs: pd.DataFrame) -> dict[str, Any]:
    """Counts per split, item overlap between splits, and gallery size per test item.

    Retrieval for RQ1 is scored at the item level: a query counts as a hit when any
    shop image of its item is in the top K. ``test_items_by_shop_images`` shows how
    many test items have 1, 2, ... shop images, which is why image-level recall
    would differ from item-level hit rate.
    """
    stats: dict[str, Any] = {"splits": {}}
    items_by_split: dict[str, set[str]] = {}
    for split in SPLITS:
        part = pairs[pairs["split"] == split]
        items_by_split[split] = set(part["item_id"])
        stats["splits"][split] = {
            "pairs": int(len(part)),
            "consumer_images": int(part["consumer_image"].nunique()),
            "shop_images": int(part["shop_image"].nunique()),
            "items": int(part["item_id"].nunique()),
        }
    stats["item_overlap"] = {
        "train_test": len(items_by_split["train"] & items_by_split["test"]),
        "train_val": len(items_by_split["train"] & items_by_split["val"]),
        "val_test": len(items_by_split["val"] & items_by_split["test"]),
    }
    test = pairs[pairs["split"] == "test"]
    shops_per_item: dict[str, set[str]] = defaultdict(set)
    for item_id, shop_image in zip(test["item_id"], test["shop_image"]):
        shops_per_item[item_id].add(shop_image)
    counts = Counter(len(images) for images in shops_per_item.values())
    stats["test_items_by_shop_images"] = {str(n): counts[n] for n in sorted(counts)}
    return stats


def bbox_statistics(boxes: pd.DataFrame) -> dict[str, Any]:
    """Number of annotated images by source (shop / consumer) and clothes type."""
    source_names = {1: "shop", 2: "consumer"}
    clothes_names = {1: "upper", 2: "lower", 3: "full"}
    by_source = boxes["source_type"].map(source_names).value_counts()
    by_clothes = boxes["clothes_type"].map(clothes_names).value_counts()
    return {
        "images": int(len(boxes)),
        "by_source": {str(k): int(v) for k, v in by_source.sort_index().items()},
        "by_clothes_type": {str(k): int(v) for k, v in by_clothes.sort_index().items()},
    }
