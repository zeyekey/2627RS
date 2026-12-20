"""Synthetic tests for scripts/deneme_parca_aday.py (per-garment lists, experiment only)."""

from __future__ import annotations

import json

from PIL import Image

from scripts.deneme_parca_aday import SCHEMA, per_garment_candidates
from src.retrieval.candidates import CatalogueIndex, photo_to_candidates
from tests.test_photo_candidates import FakeDetector, FakeEncoder, _write_vectors

BOXES = [
    {"x_1": 0, "y_1": 0, "x_2": 40, "y_2": 40, "score": 0.8, "label": 0},
    {"x_1": 40, "y_1": 0, "x_2": 100, "y_2": 80, "score": 0.5, "label": 1},
]


def test_each_garment_gets_its_own_list(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    photo = Image.new("RGB", (100, 80), "white")
    encoder = FakeEncoder({40: [1, 0, 0, 0], 60: [0, 0, 1, 0]})
    result = per_garment_candidates(photo, index=index, encoder=encoder, detector=FakeDetector(BOXES), k=2)
    assert result["schema"] == SCHEMA and "degerlendirilmedi" in result["note"]
    assert [(lst["crop_id"], lst["label"]) for lst in result["lists"]] == [(0, "top"), (1, "pants")]
    assert [c["article_id"] for c in result["lists"][0]["candidates"]] == ["0108775015", "0111565001"]
    assert result["lists"][1]["candidates"][0]["article_id"] == "0111586001"
    assert all(c["crop_id"] == lst["crop_id"] for lst in result["lists"] for c in lst["candidates"])
    json.dumps(result)


def test_each_list_equals_the_evaluated_function_with_that_crop(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    photo = Image.new("RGB", (100, 80), "white")
    encoder = FakeEncoder({40: [1, 0, 0, 0], 60: [0, 0, 1, 0]})
    result = per_garment_candidates(photo, index=index, encoder=encoder, detector=FakeDetector(BOXES), k=3)
    for lst in result["lists"]:
        one = photo_to_candidates(
            photo, index=index, encoder=encoder, detector=FakeDetector(BOXES), k=3, crop_ids=[lst["crop_id"]]
        )
        assert lst["candidates"] == one["candidates"]


def test_photo_without_boxes_gives_one_whole_photo_list(tmp_path):
    index = CatalogueIndex.load(_write_vectors(tmp_path))
    photo = Image.new("RGB", (60, 30), "white")
    result = per_garment_candidates(
        photo, index=index, encoder=FakeEncoder({60: [0, 1, 0, 0]}), detector=FakeDetector([]), k=1
    )
    assert len(result["lists"]) == 1 and result["lists"][0]["fallback"] is True
    assert result["lists"][0]["candidates"][0]["article_id"] == "0108775044"
