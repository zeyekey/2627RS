"""Read local H&M catalogue data and build a small offline image preview index."""

from __future__ import annotations

from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.explain.evidence import ATTRIBUTE_COLUMNS, ArticleEvidence


def article_key(value: str | int) -> str:
    """Return a ten-digit H&M article ID."""
    text = str(value)
    if not text.isdigit() or len(text) > 10:
        raise ValueError("Invalid article ID")
    return text.zfill(10)


def colour_features(image: Image.Image) -> np.ndarray:
    """Describe foreground colours for the lightweight preview search."""
    image = ImageOps.fit(image.convert("RGB"), (64, 64)).convert("HSV")
    pixels = np.asarray(image, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    foreground = (pixels[:, 1] > 35) | (pixels[:, 2] < 210)
    if foreground.sum() < 32:
        foreground[:] = True
    pixels = pixels[foreground]
    bins = (pixels[:, 0] * 12 // 256) * 16 + (pixels[:, 1] * 4 // 256) * 4 + pixels[:, 2] * 4 // 256
    vector = np.bincount(bins, minlength=192).astype(np.float32)
    vector = np.sqrt(vector)
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


class Catalogue:
    """Keep catalogue metadata in memory and read images only when needed."""

    def __init__(self, data: Path, cache_file: Path | None = None):
        self.data = data
        self.cache_file = cache_file
        columns = {"article_id", "prod_name", *ATTRIBUTE_COLUMNS}
        frame = pd.read_csv(data / "articles.csv", usecols=lambda col: col in columns,
                            dtype={"article_id": str}, encoding="utf-8")
        self.rows: dict[str, dict[str, Any]] = {}
        for row in frame.to_dict("records"):
            key = article_key(row["article_id"])
            self.rows[key] = {k: (None if pd.isna(v) else str(v)) for k, v in row.items()}
        self._preview: tuple[list[str], np.ndarray] | None = None
        keys = list(self.rows)
        rng = np.random.default_rng(42)
        self.pool = []
        for i in rng.permutation(len(keys)):
            key = keys[int(i)]
            if self.image_path(key).is_file():
                self.pool.append(key)
                if len(self.pool) >= 600:
                    break

    def image_path(self, key: str) -> Path:
        key = article_key(key)
        return self.data / "images" / key[:3] / (key + ".jpg")

    @lru_cache(maxsize=512)
    def thumbnail(self, key: str) -> bytes:
        """Return a small JPEG for an existing catalogue article."""
        key = article_key(key)
        if key not in self.rows:
            raise KeyError(key)
        with Image.open(self.image_path(key)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((420, 520))
            out = BytesIO()
            image.save(out, "JPEG", quality=85)
            return out.getvalue()

    def card(self, key: str) -> dict[str, str]:
        key = article_key(key)
        row = self.rows[key]
        return {
            "id": key,
            "name": row.get("prod_name") or row.get("product_type_name") or "Catalogue item",
            "type": row.get("product_type_name") or "Unknown type",
            "colour": row.get("colour_group_name") or "Unknown colour",
            "image": "/api/image/" + key,
        }

    def examples(self) -> list[dict[str, str]]:
        examples = []
        for kind in ("Dress", "Trousers", "Blouse", "Shirt", "Jacket", "Sweater", "T-shirt", "Skirt"):
            key = next((k for k in self.pool if self.rows[k].get("product_type_name") == kind), None)
            if key:
                examples.append(self.card(key))
        if not examples:
            examples = [self.card(key) for key in self.pool[:8]]
        return examples

    def preview_search(self, image: Image.Image, k: int, progress=None) -> list[dict[str, Any]]:
        """Search the deterministic local image sample using colour histograms."""
        if self._preview is None:
            fingerprint = self._preview_fingerprint() if self.cache_file else None
            if self.cache_file and self.cache_file.is_file():
                try:
                    with np.load(self.cache_file, allow_pickle=False) as saved:
                        keys = saved["keys"].tolist()
                        vectors = saved["vectors"]
                        if (str(saved["fingerprint"].item()) == fingerprint and keys
                                and set(keys).issubset(self.pool)
                                and vectors.shape == (len(keys), 192)
                                and np.all(np.isfinite(vectors))):
                            self._preview = keys, vectors
                except (OSError, ValueError, KeyError, EOFError):
                    pass
        if self._preview is None:
            keys, vectors = [], []
            for n, key in enumerate(self.pool):
                if progress and n % 50 == 0:
                    progress(f"Building the colour preview index: {n}/{len(self.pool)} images.")
                try:
                    with Image.open(self.image_path(key)) as source:
                        source.draft("RGB", (96, 96))
                        vectors.append(colour_features(source))
                        keys.append(key)
                except (OSError, ValueError):
                    continue
            if not vectors:
                raise ValueError("No readable catalogue images found")
            self._preview = keys, np.stack(vectors)
            if self.cache_file:
                self._save_preview(fingerprint, *self._preview)
        keys, vectors = self._preview
        scores = vectors @ colour_features(image)
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            {"article_id": keys[int(i)], "visual_score": float(scores[i]), "rank": rank}
            for rank, i in enumerate(order, 1)
        ]

    def _preview_fingerprint(self) -> str:
        digest = hashlib.sha256(b"colour-preview-v2")
        digest.update(str(self.data.resolve()).encode("utf-8"))
        for key in self.pool:
            try:
                stat = self.image_path(key).stat()
                digest.update(f"{key}:{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
            except OSError:
                digest.update(key.encode("ascii"))
        return digest.hexdigest()

    def _save_preview(self, fingerprint: str, keys: list[str], vectors: np.ndarray) -> None:
        """Write an atomic local cache under the ignored outputs directory."""
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.cache_file.parent, suffix=".npz", delete=False) as tmp:
                temp_path = Path(tmp.name)
                np.savez(tmp, fingerprint=np.asarray(fingerprint), keys=np.asarray(keys), vectors=vectors)
            temp_path.replace(self.cache_file)
        except OSError:
            if "temp_path" in locals():
                temp_path.unlink(missing_ok=True)

    def evidence(self, key: str) -> ArticleEvidence:
        key = article_key(key)
        row = self.rows[key]
        return ArticleEvidence(article_id=int(key), **{field: row.get(field) for field in ATTRIBUTE_COLUMNS})
