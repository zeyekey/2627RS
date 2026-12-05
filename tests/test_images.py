"""Synthetic checks for the catalogue image path convention; not yet run on real data."""

from pathlib import Path

import pytest

from src.data.images import article_image_path


def test_article_image_path_pads_id_and_uses_first_three_digits() -> None:
    assert article_image_path("images", 12345) == Path("images/000/0000012345.jpg")


def test_article_image_path_rejects_invalid_ids() -> None:
    with pytest.raises(ValueError):
        article_image_path("images", "12x")
    with pytest.raises(ValueError):
        article_image_path("images", "12345678901")
