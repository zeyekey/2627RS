"""Garment boxes from Grounding DINO for the RQ1 detector-crop condition (Section III.F).

The detector settings are fixed in ``configs/rq1_detector.json`` before any run on the
test split. Box selection follows the authors' inference code: a box is kept when its
highest token probability exceeds ``box_threshold``; overlapping boxes are removed with
NMS and at most ``max_boxes`` boxes are kept per image. An image without any box is
used whole.

The selection logic (:func:`category_of_tokens`, :func:`select_boxes`) is plain NumPy
so it can be unit-tested without torch. :class:`GroundingDinoDetector` needs torch and
transformers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

BOX_COLUMNS = ["x_1", "y_1", "x_2", "y_2"]
CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "rq1_detector.json"


def load_detector_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("model_id", "prompt", "box_threshold", "nms_iou", "max_boxes"):
        if key not in config:
            raise ValueError(f"{path}: missing {key!r}")
    return config


def read_boxes(path: str | Path) -> pd.DataFrame:
    """Saved detector boxes without broken lines or duplicates left by an interrupted run."""
    rows = pd.read_csv(path, on_bad_lines="skip").dropna()
    rows = rows.drop_duplicates(["image_name", "box_rank"], keep="last")
    for column in ["box_rank", *BOX_COLUMNS, "fallback"]:
        rows[column] = rows[column].astype("int64")
    return rows.sort_values(["image_name", "box_rank"]).reset_index(drop=True)


def crop_table(images: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """One row per crop, in the order of ``images``, with ``group`` = image row number.

    Rows of one image are contiguous and sorted by ``box_rank``; ``cache_key`` ties a
    cached embedding to the exact box, so changed boxes are never served from cache.
    """
    order = pd.Series(np.arange(len(images)), index=images["image_name"].to_numpy())
    crops = boxes[boxes["image_name"].isin(order.index)].copy()
    missing = len(order) - crops["image_name"].nunique()
    if missing:
        raise ValueError(f"{missing} images have no detector rows; run scripts/rq1_detect.py first")
    crops["group"] = crops["image_name"].map(order).astype("int64")
    crops = crops.sort_values(["group", "box_rank"]).reset_index(drop=True)
    crops["cache_key"] = crops["image_name"] + "|" + crops[BOX_COLUMNS].astype(str).agg(",".join, axis=1)
    return crops


def prompt_categories(prompt: str) -> list[str]:
    return [part.strip() for part in prompt.split(".") if part.strip()]


def category_of_tokens(tokens: Sequence[str], n_categories: int) -> np.ndarray:
    """Category index for every token position (-1 for special tokens and '.')."""
    out = np.full(len(tokens), -1, dtype="int64")
    current = 0
    for pos, tok in enumerate(tokens):
        if tok in ("[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"):
            continue
        if tok == ".":
            current += 1
            continue
        if current < n_categories:
            out[pos] = current
    return out


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    return float(_iou(np.asarray(a, dtype="float64"), np.asarray([b], dtype="float64"))[0])


def select_boxes(
    probs: np.ndarray,
    boxes_cxcywh: np.ndarray,
    width: int,
    height: int,
    *,
    box_threshold: float,
    nms_iou: float,
    max_boxes: int,
    token_category: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Kept boxes of one image, best first, in pixel ``x_1, y_1, x_2, y_2``.

    ``probs`` is ``(n_queries, n_tokens)`` (sigmoid of the detector logits) and
    ``boxes_cxcywh`` is ``(n_queries, 4)`` normalised centre/size boxes.
    """
    probs = np.asarray(probs, dtype="float64")
    scores = probs.max(axis=1)
    keep = np.flatnonzero(scores > box_threshold)
    if keep.size == 0:
        return []
    cx, cy, w, h = (np.asarray(boxes_cxcywh, dtype="float64")[keep].T)
    xyxy = np.stack([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height], axis=1)
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)
    order = np.argsort(-scores[keep], kind="stable")
    chosen: list[int] = []
    for i in order:
        if chosen and np.any(_iou(xyxy[i], xyxy[chosen]) > nms_iou):
            continue
        chosen.append(int(i))
        if len(chosen) == max_boxes:
            break
    out = []
    for i in chosen:
        q = keep[i]
        label = -1
        if token_category is not None:
            valid = token_category >= 0
            if valid.any():
                label = int(token_category[valid][np.argmax(probs[q][valid])])
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy[i])
        out.append({"x_1": x1, "y_1": y1, "x_2": x2, "y_2": y2, "score": round(float(scores[q]), 4), "label": label})
    return out


class GroundingDinoDetector:
    """Frozen Grounding DINO (Hugging Face transformers), one prompt for all images."""

    def __init__(self, config: dict[str, Any], device: str | None = None, fp16: bool = False):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # fp16 = autocast on the GPU (weights stay fp32); chosen for run time only
        self.fp16 = bool(fp16 and self.device == "cuda")
        self.processor = AutoProcessor.from_pretrained(config["model_id"])
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(config["model_id"]).to(self.device).eval()
        self.categories = prompt_categories(config["prompt"])
        self._token_category: dict[tuple[int, ...], np.ndarray] = {}

    def _categories_for(self, input_ids) -> np.ndarray:
        """Token -> category map from the ids the processor actually produced."""
        key = tuple(int(i) for i in input_ids)
        if key not in self._token_category:
            tokens = self.processor.tokenizer.convert_ids_to_tokens(list(key))
            self._token_category[key] = category_of_tokens(tokens, len(self.categories))
        return self._token_category[key]

    def detect(self, images: list) -> list[list[dict[str, Any]]]:
        """Boxes for a batch of PIL images of the same size (no padding inside a batch)."""
        torch = self.torch
        sizes = {img.size for img in images}
        if len(sizes) != 1:
            raise ValueError("a batch must contain images of one size")
        inputs = self.processor(images=images, text=[self.config["prompt"]] * len(images), return_tensors="pt")
        token_category = self._categories_for(inputs["input_ids"][0])
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.fp16):
            outputs = self.model(**inputs)
        probs = outputs.logits.sigmoid().float().cpu().numpy()
        boxes = outputs.pred_boxes.float().cpu().numpy()
        # positions after the prompt are padding (logit -inf); keep exactly the prompt tokens
        n_tok = min(probs.shape[2], len(token_category))
        width, height = images[0].size
        return [
            select_boxes(
                probs[b, :, :n_tok],
                boxes[b],
                width,
                height,
                box_threshold=float(self.config["box_threshold"]),
                nms_iou=float(self.config["nms_iou"]),
                max_boxes=int(self.config["max_boxes"]),
                token_category=token_category[:n_tok],
            )
            for b in range(len(images))
        ]
