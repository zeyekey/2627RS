"""H&M catalogue image path helpers."""

from __future__ import annotations

from pathlib import Path


def article_image_path(images_dir: str | Path, article_id: str | int) -> Path:
    """Return ``images_dir/<aaa>/<aaaaaaaaaa>.jpg`` with a zero-padded 10-digit id.

    Example: ``article_image_path("images", 12345)`` → ``images/000/0000012345.jpg``.
    """
    raw = str(article_id)
    if not raw.isdigit() or len(raw) > 10:
        raise ValueError(f"invalid article_id for image path: {article_id!r}")

    padded = raw.zfill(10)
    folder = padded[:3]
    return Path(images_dir) / folder / f"{padded}.jpg"
