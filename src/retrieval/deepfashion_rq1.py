"""Query and gallery tables for RQ1 on the DeepFashion Consumer-to-Shop test split.

Protocol (Section III, P5): queries are the test consumer images, the gallery is the
test shop images, and a query counts as a hit when any shop image of its item is in
the top K. No model is trained, so the train and val splits are not used.

This module needs no deep-learning libraries, so it can be unit-tested anywhere.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from PIL import Image

BOX_COLUMNS = ["x_1", "y_1", "x_2", "y_2"]


def build_test_tables(pairs: pd.DataFrame, boxes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(queries, gallery)`` for the test split.

    ``pairs`` comes from :func:`src.data.deepfashion.load_eval_partition` and ``boxes``
    from :func:`src.data.deepfashion.load_bboxes`. Both returned tables have the columns
    ``image_name``, ``item_id``, ``clothes_type``, ``x_1``, ``y_1``, ``x_2``, ``y_2`` and
    are sorted by ``image_name`` so that runs are deterministic.
    """
    test = pairs[pairs["split"] == "test"]
    if test.empty:
        raise ValueError("no test pairs found")

    queries = test[["consumer_image", "item_id"]].drop_duplicates().rename(columns={"consumer_image": "image_name"})
    gallery = test[["shop_image", "item_id"]].drop_duplicates().rename(columns={"shop_image": "image_name"})
    for name, table in (("consumer", queries), ("shop", gallery)):
        dup = table["image_name"].duplicated()
        if dup.any():
            first = table.loc[dup, "image_name"].iloc[0]
            raise ValueError(f"{name} image mapped to more than one item, e.g. {first}")

    box_table = boxes.set_index("image_name")[["clothes_type", *BOX_COLUMNS]]
    out = []
    for name, table in (("consumer", queries), ("shop", gallery)):
        joined = table.join(box_table, on="image_name", how="left")
        missing = joined["x_1"].isna()
        if missing.any():
            first = joined.loc[missing, "image_name"].iloc[0]
            raise ValueError(f"{int(missing.sum())} {name} images have no ground-truth box, e.g. {first}")
        joined[["clothes_type", *BOX_COLUMNS]] = joined[["clothes_type", *BOX_COLUMNS]].astype("int32")
        out.append(joined.sort_values("image_name").reset_index(drop=True))
    return out[0], out[1]


def crop_box(image: Image.Image, box: Sequence[int]) -> Image.Image:
    """Crop ``image`` to ``(x_1, y_1, x_2, y_2)``, clamped to the image borders.

    Falls back to the full image when the clamped box is empty.
    """
    width, height = image.size
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return image
    return image.crop((x1, y1, x2, y2))
