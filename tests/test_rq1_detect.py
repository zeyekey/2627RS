"""Detector box selection and crop tables (NumPy/pandas only; no torch)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.retrieval.detect import (
    CONFIG_PATH,
    box_iou,
    category_of_tokens,
    crop_table,
    load_detector_config,
    prompt_categories,
    read_boxes,
    select_boxes,
)


def test_config_is_complete_and_prompt_matches_categories() -> None:
    config = load_detector_config()
    assert config["box_threshold"] == 0.35 and config["max_boxes"] == 3
    assert prompt_categories(config["prompt"])[0] == "top"
    assert set(config["conditions"]) == {"det", "det_both"}
    assert json.loads(Path(CONFIG_PATH).read_text(encoding="utf-8"))["report_both_conditions"] is True


def test_category_of_tokens_skips_special_tokens_and_dots() -> None:
    tokens = ["[CLS]", "top", ".", "t", "-", "shirt", ".", "dress", ".", "[SEP]"]
    assert category_of_tokens(tokens, 3).tolist() == [-1, 0, -1, 1, 1, 1, -1, 2, -1, -1]


def test_select_boxes_threshold_nms_and_max_boxes() -> None:
    # 4 candidate boxes, 3 tokens (categories 0, 1, 1)
    probs = np.array([
        [0.9, 0.1, 0.1],   # strong, category 0
        [0.1, 0.8, 0.2],   # almost the same box as #0 -> removed by NMS
        [0.1, 0.2, 0.6],   # separate box, category 1
        [0.3, 0.2, 0.1],   # below threshold
    ])
    boxes = np.array([[0.25, 0.25, 0.5, 0.5], [0.26, 0.25, 0.5, 0.5], [0.75, 0.75, 0.3, 0.3], [0.5, 0.5, 1, 1]])
    out = select_boxes(probs, boxes, 200, 100, box_threshold=0.35, nms_iou=0.5, max_boxes=3,
                       token_category=np.array([0, 1, 1]))
    assert [b["label"] for b in out] == [0, 1]
    assert out[0] == {"x_1": 0, "y_1": 0, "x_2": 100, "y_2": 50, "score": 0.9, "label": 0}
    assert select_boxes(probs, boxes, 200, 100, box_threshold=0.95, nms_iou=0.5, max_boxes=3) == []
    assert len(select_boxes(probs, boxes, 200, 100, box_threshold=0.35, nms_iou=0.5, max_boxes=1)) == 1


def test_box_iou() -> None:
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    assert box_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


def test_read_boxes_and_crop_table(tmp_path: Path) -> None:
    path = tmp_path / "boxes.csv"
    path.write_text(
        "image_name,box_rank,x_1,y_1,x_2,y_2,score,label,fallback\n"
        "b.jpg,1,5,5,9,9,0.5,2,0\n"
        "b.jpg,0,0,0,9,9,0.7,1,0\n"
        "a.jpg,0,0,0,20,20,0.0,-1,1\n"
        "b.jpg,1,5,5,9,9,0.5,2,0\n"        # duplicate from a resumed run
        "c.jpg,0,1,1\n",                   # broken last line of an interrupted run
        encoding="utf-8",
    )
    boxes = read_boxes(path)
    assert len(boxes) == 3
    images = pd.DataFrame({"image_name": ["b.jpg", "a.jpg"]})
    crops = crop_table(images, boxes)
    assert crops["image_name"].tolist() == ["b.jpg", "b.jpg", "a.jpg"]
    assert crops["group"].tolist() == [0, 0, 1]
    assert crops["box_rank"].tolist() == [0, 1, 0]
    assert crops["cache_key"].iloc[0] == "b.jpg|0,0,9,9"
    with pytest.raises(ValueError, match="no detector rows"):
        crop_table(pd.DataFrame({"image_name": ["z.jpg"]}), boxes)
