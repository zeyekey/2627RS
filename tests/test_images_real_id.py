"""Synthetic path checks for real-format H&M article IDs; no image is opened."""

from __future__ import annotations

from pathlib import Path

from src.data.images import article_image_path


def test_integer_article_id_has_expected_image_path() -> None:
    assert article_image_path("images", 108775015) == Path("images") / "010" / "0108775015.jpg"


def test_ten_digit_string_keeps_its_leading_zeroes() -> None:
    assert article_image_path("images", "0108775015") == Path("images") / "010" / "0108775015.jpg"
