"""Photo-to-candidates: a street photo in, the closest H&M articles out (workstream B, part 6).

This is the photo path of the architecture plan: the photo is cropped by the same
detector as in RQ1, each crop is embedded by a frozen encoder, and the H&M catalogue is
searched exactly. An article's visual score is the highest cosine similarity between any
crop of the photo and the article's catalogue image (the max over crop pairs of the RQ1
``det`` condition). The list goes to workstream A (personal re-ranking) and C
(explanations); its JSON format is described in ``docs/rq1_result_schema.md``.

The catalogue vectors come from ``notebooks/hm_item_vectors_kaggle.py`` (one row per row
of ``articles.csv``, sorted by ``article_id``; zero vectors for articles without an
image). Articles without an image are left out of the index.

Only NumPy, pandas and Pillow are needed here. The detector and the encoder are passed
in, so the module can be tested without torch: anything with ``detect([image])`` (as
:class:`src.retrieval.detect.GroundingDinoDetector`) and ``name`` + ``embed_images(images)``
(as :class:`src.retrieval.embed.FrozenImageEncoder`) works.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
from PIL import Image

from src.retrieval.deepfashion_rq1 import crop_box
from src.retrieval.multicrop import max_pool_topk

SCHEMA = "photo_to_candidates/v1"
DETECTOR_KEYS = ("model_id", "prompt", "box_threshold", "nms_iou", "max_boxes")


class Detector(Protocol):
    def detect(self, images: list) -> list[list[dict[str, Any]]]: ...


class ImageEncoder(Protocol):
    name: str

    def embed_images(self, images: list) -> np.ndarray: ...


def format_article_id(article_id: int | str) -> str:
    """H&M article ids are 10 digits with leading zeros (``0108775015``)."""
    return f"{int(article_id):010d}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unit_rows(vectors: np.ndarray, what: str, atol: float = 1e-2) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError(f"{what}: expected a non-empty 2-D array")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.abs(norms - 1.0) <= atol):
        raise ValueError(f"{what}: vectors are not L2-normalised (norms {norms.min():.4f}..{norms.max():.4f})")
    return vectors / norms[:, None]


@dataclass(frozen=True)
class CatalogueIndex:
    """Exact inner-product index over the H&M articles that have a catalogue image."""

    encoder: str
    article_ids: np.ndarray  # int64, one per row of ``vectors``
    vectors: np.ndarray  # float32, L2-normalised
    source: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, vector_dir: str | Path, encoder: str = "fashionclip", *, check_sha256: bool = True) -> "CatalogueIndex":
        """Read the Kaggle notebook's output folder for one encoder."""
        folder = Path(vector_dir)
        vector_file = folder / f"{encoder}_vectors_fp16.npy"
        for path in (folder / "article_ids.npy", folder / "has_image.npy", vector_file):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; run notebooks/hm_item_vectors_kaggle.py first")
        article_ids = np.load(folder / "article_ids.npy").astype("int64")
        has_image = np.load(folder / "has_image.npy").astype(bool)
        vectors = np.load(vector_file)
        if not (len(article_ids) == len(has_image) == len(vectors)):
            raise ValueError("article_ids, has_image and vectors must have one row per article")
        if np.any(np.diff(article_ids) <= 0):
            raise ValueError("article_ids must be sorted and unique (the notebook's row order)")

        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        expected = manifest.get("sha256", {}).get(vector_file.name)
        sha = _sha256(vector_file)
        if check_sha256 and expected and expected != sha:
            raise ValueError(f"{vector_file.name}: SHA-256 differs from manifest.json; the file was changed or truncated")
        if np.any(vectors[~has_image] != 0):
            raise ValueError("articles without an image must have zero vectors")

        kept = _unit_rows(vectors[has_image], f"{vector_file.name} (articles with an image)")
        source = {
            "vector_file": vector_file.name,
            "vector_sha256": sha,
            "model_id": manifest.get("models", {}).get(encoder),
            "n_articles": int(len(article_ids)),
            "n_indexed": int(has_image.sum()),
            "n_without_image": int((~has_image).sum()),
        }
        return cls(encoder=encoder, article_ids=article_ids[has_image], vectors=kept, source=source)

    def __len__(self) -> int:
        return len(self.article_ids)

    def search(self, crop_vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Top ``k`` rows for one photo given its crop vectors.

        Returns ``(scores, rows, best_crop)``: the article's visual score (max cosine over
        the crops), its row in the index, and the crop that gave that score. Ties go to the
        lower row, i.e. the lower article id, as in RQ1.
        """
        crops = _unit_rows(crop_vectors, "crop vectors")
        if crops.shape[1] != self.vectors.shape[1]:
            raise ValueError(f"crop vectors have {crops.shape[1]} dimensions, the index {self.vectors.shape[1]}")
        if k < 1:
            raise ValueError("k must be at least 1")
        scores, rows = max_pool_topk(
            crops, np.zeros(len(crops), dtype="int64"), self.vectors, np.arange(len(self.vectors)), k
        )
        scores, rows = scores[0], rows[0]
        best_crop = np.argmax(crops @ self.vectors[rows].T, axis=0)
        return scores, rows, best_crop


def photo_crops(image: Image.Image, detector: Detector | None, categories: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Garment crops of one photo; the whole photo when the detector finds nothing (RQ1 rule)."""
    width, height = image.size
    boxes = detector.detect([image])[0] if detector is not None else []
    if not boxes:
        return [{"crop_id": 0, "box": [0, 0, width, height], "label": None, "score": None, "fallback": True}]
    crops = []
    for i, b in enumerate(boxes):
        label = b.get("label", -1)
        name = categories[label] if categories is not None and 0 <= label < len(categories) else None
        crops.append(
            {
                "crop_id": i,
                "box": [int(b["x_1"]), int(b["y_1"]), int(b["x_2"]), int(b["y_2"])],
                "label": name,
                "score": b.get("score"),
                "fallback": False,
            }
        )
    return crops


def photo_to_candidates(
    photo: str | Path | Image.Image,
    *,
    index: CatalogueIndex,
    encoder: ImageEncoder,
    detector: Detector | None = None,
    detector_config: dict[str, Any] | None = None,
    k: int = 100,
    crop_ids: Sequence[int] | None = None,
    photo_id: str | None = None,
) -> dict[str, Any]:
    """Top ``k`` H&M articles for one photo, as a JSON-ready dict (schema ``photo_to_candidates/v1``).

    ``crop_ids`` restricts the search to garments the shopper picked; by default every
    crop is used, which is the setting RQ1 evaluated (max over crops).
    """
    if encoder.name != index.encoder:
        raise ValueError(f"query encoder {encoder.name!r} and catalogue index {index.encoder!r} must be the same model")
    if isinstance(photo, Image.Image):
        image = photo.convert("RGB")
        name = photo_id or "in-memory image"
    else:
        with Image.open(photo) as img:
            image = img.convert("RGB")
        name = photo_id or Path(photo).name

    categories = getattr(detector, "categories", None)
    crops = photo_crops(image, detector, categories)
    if crop_ids is None:
        used = crops
    else:
        wanted = set(int(c) for c in crop_ids)
        used = [c for c in crops if c["crop_id"] in wanted]
        if not used:
            raise ValueError(f"none of crop_ids {sorted(wanted)} exists; the photo has crops {[c['crop_id'] for c in crops]}")

    vectors = encoder.embed_images([crop_box(image, c["box"]) for c in used])
    if len(vectors) != len(used):
        raise ValueError("the encoder must return one vector per crop")
    scores, rows, best = index.search(vectors, k)

    candidates = [
        {
            "rank": r + 1,
            "article_id": format_article_id(index.article_ids[row]),
            "visual_score": round(float(score), 6),
            "crop_id": used[int(b)]["crop_id"],
        }
        for r, (score, row, b) in enumerate(zip(scores, rows, best))
    ]
    return {
        "schema": SCHEMA,
        "photo": name,
        "image_size": list(image.size),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "encoder": index.encoder,
        "encoder_model_id": index.source.get("model_id"),
        "detector": None
        if detector is None
        else {key: (detector_config or {}).get(key) for key in DETECTOR_KEYS},
        "crop_selection": "all" if crop_ids is None else "user",
        "crops": crops,
        "used_crop_ids": [c["crop_id"] for c in used],
        "k": len(candidates),
        "index": dict(index.source),
        "candidates": candidates,
    }


def write_candidates(result: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path
