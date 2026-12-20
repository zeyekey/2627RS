"""Synthetic tests for src/retrieval/candidates.py (no torch, no H&M or DeepFashion data)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from src.retrieval.candidates import (
    SCHEMA,
    CatalogueIndex,
    format_article_id,
    photo_crops,
    photo_to_candidates,
)


def _unit(v):
    v = np.asarray(v, dtype="float32")
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# five articles in notebook order; the third has no image (zero vector)
IDS = np.array([108775015, 108775044, 110065001, 111565001, 111586001], dtype="int64")
HAS = np.array([True, True, False, True, True])
VECS = np.zeros((5, 4), dtype="float32")
VECS[0] = _unit([1, 0, 0, 0])
VECS[1] = _unit([0, 1, 0, 0])
VECS[3] = _unit([1, 1, 0, 0])
VECS[4] = _unit([0, 0, 1, 0])


def _write_vectors(folder, vecs=VECS, sha=None):
    np.save(folder / "article_ids.npy", IDS)
    np.save(folder / "has_image.npy", HAS)
    path = folder / "fashionclip_vectors_fp16.npy"
    np.save(path, vecs.astype("float16"))
    digest = sha or hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"models": {"fashionclip": "patrickjohncyh/fashion-clip"}, "sha256": {path.name: digest}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


class FakeEncoder:
    """Maps a crop to a vector by its width, so each crop has a known direction."""

    def __init__(self, table, name="fashionclip"):
        self.table = table
        self.name = name
        self.seen = []

    def embed_images(self, images):
        self.seen.append([img.size for img in images])
        return _unit([self.table[img.size[0]] for img in images])


class FakeDetector:
    categories = ["top", "pants"]

    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, images):
        assert len(images) == 1
        return [list(self.boxes)]


def test_format_article_id_keeps_leading_zero():
    assert format_article_id(108775015) == "0108775015"
    assert format_article_id("108775015") == "0108775015"


def test_load_skips_articles_without_image_and_records_source(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    assert len(index) == 4
    assert index.article_ids.tolist() == [108775015, 108775044, 111565001, 111586001]
    assert np.allclose(np.linalg.norm(index.vectors, axis=1), 1.0, atol=1e-6)
    assert index.source["n_without_image"] == 1
    assert index.source["model_id"] == "patrickjohncyh/fashion-clip"


def test_load_rejects_changed_vector_file(tmp_path):
    _write_vectors(tmp_path, sha="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        CatalogueIndex.load(tmp_path)


def test_load_rejects_non_unit_vectors(tmp_path):
    bad = VECS.copy()
    bad[0] *= 3
    with pytest.raises(ValueError, match="normalised"):
        CatalogueIndex.load(_write_vectors(tmp_path, vecs=bad), check_sha256=False)


def test_search_scores_each_article_by_its_best_crop(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    crops = _unit([[1, 0, 0, 0], [0, 0, 1, 0]])
    scores, rows, best = index.search(crops, k=4)
    # articles 0 and 4 match one crop exactly; article 3 is 45 degrees from crop 0
    assert [int(index.article_ids[r]) for r in rows[:3]] == [108775015, 111586001, 111565001]
    assert np.allclose(scores[:3], [1.0, 1.0, np.sqrt(0.5)], atol=1e-3)
    assert best[:3].tolist() == [0, 1, 0]


def test_search_breaks_ties_by_lower_article_id(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    scores, rows, _ = index.search(_unit([[1, 1, 0, 0]]) * 1.0, k=2)
    assert int(index.article_ids[rows[0]]) == 111565001  # exact match first
    # articles 0 and 1 tie at cos 45 degrees; k=3 must list the lower id first
    _, rows3, _ = index.search(_unit([[1, 1, 0, 0]]), k=3)
    assert [int(index.article_ids[r]) for r in rows3[1:]] == [108775015, 108775044]


def test_photo_to_candidates_uses_every_crop_and_tags_the_matching_one(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    photo = Image.new("RGB", (100, 80), "white")
    detector = FakeDetector(
        [
            {"x_1": 0, "y_1": 0, "x_2": 40, "y_2": 40, "score": 0.8, "label": 0},
            {"x_1": 40, "y_1": 0, "x_2": 100, "y_2": 80, "score": 0.5, "label": 1},
        ]
    )
    encoder = FakeEncoder({40: [1, 0, 0, 0], 60: [0, 0, 1, 0]})
    result = photo_to_candidates(photo, index=index, encoder=encoder, detector=detector, k=3, photo_id="demo1")
    assert result["schema"] == SCHEMA
    assert result["crop_selection"] == "all" and result["used_crop_ids"] == [0, 1]
    assert [c["label"] for c in result["crops"]] == ["top", "pants"]
    top = result["candidates"]
    assert [c["article_id"] for c in top] == ["0108775015", "0111586001", "0111565001"]
    assert [c["crop_id"] for c in top] == [0, 1, 0]
    assert [c["rank"] for c in top] == [1, 2, 3]
    json.dumps(result)  # JSON-ready


def test_photo_without_boxes_falls_back_to_the_whole_photo(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    photo = Image.new("RGB", (60, 30), "white")
    encoder = FakeEncoder({60: [0, 1, 0, 0]})
    result = photo_to_candidates(photo, index=index, encoder=encoder, detector=FakeDetector([]), k=1)
    assert result["crops"] == [{"crop_id": 0, "box": [0, 0, 60, 30], "label": None, "score": None, "fallback": True}]
    assert result["candidates"][0]["article_id"] == "0108775044"


def test_shopper_can_pick_one_crop(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    photo = Image.new("RGB", (100, 80), "white")
    detector = FakeDetector(
        [
            {"x_1": 0, "y_1": 0, "x_2": 40, "y_2": 40, "score": 0.8, "label": 0},
            {"x_1": 40, "y_1": 0, "x_2": 100, "y_2": 80, "score": 0.5, "label": 1},
        ]
    )
    encoder = FakeEncoder({40: [1, 0, 0, 0], 60: [0, 0, 1, 0]})
    result = photo_to_candidates(photo, index=index, encoder=encoder, detector=detector, k=1, crop_ids=[1])
    assert encoder.seen == [[(60, 80)]]
    assert result["crop_selection"] == "user" and result["used_crop_ids"] == [1]
    assert result["candidates"][0]["article_id"] == "0111586001"
    with pytest.raises(ValueError, match="crop_ids"):
        photo_to_candidates(photo, index=index, encoder=encoder, detector=detector, k=1, crop_ids=[7])


def test_encoder_must_match_the_index(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    with pytest.raises(ValueError, match="same model"):
        photo_to_candidates(
            Image.new("RGB", (10, 10)), index=index, encoder=FakeEncoder({10: [1, 0, 0, 0]}, name="clip"), k=1
        )


def test_k_larger_than_catalogue_returns_every_indexed_article(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    result = photo_to_candidates(
        Image.new("RGB", (10, 10)), index=index, encoder=FakeEncoder({10: [1, 0, 0, 0]}), k=50
    )
    assert result["k"] == 4 and len(result["candidates"]) == 4
    assert "0110065001" not in {c["article_id"] for c in result["candidates"]}  # no image, not indexed


def test_photo_crops_without_detector_is_whole_image():
    crops = photo_crops(Image.new("RGB", (5, 7)), None)
    assert crops[0]["box"] == [0, 0, 5, 7] and crops[0]["fallback"] is True
