"""FashionCLIP catalogue vectors for the VBPR visual term.

The files are the ones written by ``notebooks/hm_item_vectors_kaggle.py``.
Articles without an image keep a zero vector. This loader does not drop those
rows: VBPR uses ``v_i = 0`` for them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class VisualFeatures:
    article_ids: np.ndarray
    vectors: np.ndarray
    source: dict[str, Any]


def load_visual_features(folder: str | Path, encoder: str = "fashionclip") -> VisualFeatures:
    """Load one encoder's catalogue matrix, including zero rows."""
    root = Path(folder)
    vector_path = root / f"{encoder}_vectors_fp16.npy"
    for path in (root / "article_ids.npy", root / "has_image.npy", vector_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run notebooks/hm_item_vectors_kaggle.py first")

    article_ids = np.load(root / "article_ids.npy").astype(np.int64)
    has_image = np.load(root / "has_image.npy").astype(bool)
    vectors = np.load(vector_path).astype(np.float32)
    if not (len(article_ids) == len(has_image) == len(vectors)):
        raise ValueError("article_ids, has_image and vectors must have one row per article")
    if np.any(np.diff(article_ids) <= 0):
        raise ValueError("article_ids must be sorted and unique")
    if vectors.ndim != 2:
        raise ValueError("vectors must be a 2-D array")
    if np.any(vectors[~has_image] != 0):
        raise ValueError("articles without an image must have zero vectors")

    manifest_path = root / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("sha256", {}).get(vector_path.name)
        actual = _sha256(vector_path)
        if expected and expected != actual:
            raise ValueError(f"{vector_path.name}: SHA-256 differs from manifest.json")
    else:
        actual = _sha256(vector_path)

    if has_image.any():
        rows = vectors[has_image]
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        vectors[has_image] = rows / np.maximum(norms, 1e-12)
    vectors[~has_image] = 0.0

    source = {
        "encoder": encoder,
        "vector_file": vector_path.name,
        "vector_sha256": actual,
        "model_id": manifest.get("models", {}).get(encoder),
        "n_articles": int(len(article_ids)),
        "n_with_image": int(has_image.sum()),
        "n_without_image": int((~has_image).sum()),
    }
    return VisualFeatures(article_ids=article_ids, vectors=np.ascontiguousarray(vectors), source=source)
