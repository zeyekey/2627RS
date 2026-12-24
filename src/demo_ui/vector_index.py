"""Memory-bounded exact FashionCLIP search for the local demo."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class MemoryMappedIndex:
    """Search fp16 vectors in small float32 blocks without copying the catalogue."""

    encoder = "fashionclip"

    def __init__(self, folder: Path, block_size: int = 4096):
        names = ("article_ids.npy", "has_image.npy", "fashionclip_vectors_fp16.npy")
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        for name in names:
            expected = manifest.get("sha256", {}).get(name)
            if expected and file_sha256(folder / name) != expected:
                raise ValueError(name + " does not match the manifest SHA-256.")
        self.article_ids = np.load(folder / names[0], mmap_mode="r", allow_pickle=False)
        self.has_image = np.load(folder / names[1], mmap_mode="r", allow_pickle=False)
        self.vectors = np.load(folder / names[2], mmap_mode="r", allow_pickle=False)
        if (self.article_ids.ndim != 1 or self.has_image.shape != self.article_ids.shape
                or self.vectors.ndim != 2 or len(self.vectors) != len(self.article_ids)
                or np.any(np.diff(self.article_ids) <= 0) or not np.any(self.has_image)):
            raise ValueError("Invalid catalogue vector shapes or article ordering.")
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.source = {"model_id": manifest.get("models", {}).get(self.encoder),
                       "n_indexed": int(np.sum(self.has_image)),
                       "vector_file": names[2]}

    def __len__(self):
        return int(np.sum(self.has_image))

    def search(self, crop_vectors: np.ndarray, k: int):
        query = np.asarray(crop_vectors, dtype=np.float32)
        if query.ndim != 2 or query.shape[1] != self.vectors.shape[1] or not len(query):
            raise ValueError("Query vector dimensions do not match the catalogue.")
        if k < 1 or not np.all(np.isfinite(query)):
            raise ValueError("Invalid search input.")
        norms = np.linalg.norm(query, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Query vectors must be nonzero.")
        query = query / norms
        scores = np.full(len(self.article_ids), -np.inf, dtype=np.float32)
        best = np.zeros(len(self.article_ids), dtype=np.int32)
        for start in range(0, len(scores), self.block_size):
            end = min(start + self.block_size, len(scores))
            mask = np.asarray(self.has_image[start:end], dtype=bool)
            if not np.any(mask):
                continue
            block = np.asarray(self.vectors[start:end], dtype=np.float32)
            norms = np.linalg.norm(block, axis=1)
            valid = mask & np.isfinite(norms) & (norms > 0)
            if not np.any(valid):
                continue
            positions = np.flatnonzero(valid)
            sim = query @ (block[valid] / norms[valid, None]).T
            scores[start + positions] = np.max(sim, axis=0)
            best[start + positions] = np.argmax(sim, axis=0)
        order = np.argsort(-scores, kind="stable")
        order = order[np.isfinite(scores[order])][:k]
        return scores[order], order, best[order]
