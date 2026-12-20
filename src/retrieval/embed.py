"""Frozen CLIP / FashionCLIP image embeddings (RQ1, Section III.E item 2, P11).

Both encoders are ViT-B/32 models with 512-d outputs and use their own Hugging Face
image processor (resize + centre crop to 224 px), so resolution and index settings are
the same for both. Vectors are L2-normalised, so inner product = cosine similarity.

Requires ``torch`` and ``transformers`` (see ``requirements-rq1.txt``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPImageProcessor, CLIPModel

from src.retrieval.deepfashion_rq1 import BOX_COLUMNS, crop_box

MODEL_IDS = {
    "clip": "openai/clip-vit-base-patch32",
    "fashionclip": "patrickjohncyh/fashion-clip",
}


class ImageTableDataset(Dataset):
    """Loads the images of a table, optionally cropped to the table's box columns.

    ``crop``: ``gt`` (ground-truth box), ``box`` (any box in the table, e.g. a detector
    crop) or ``full`` (whole image).
    """

    def __init__(self, data_dir: str | Path, table: pd.DataFrame, crop: str, processor: CLIPImageProcessor):
        if crop not in ("gt", "box", "full"):
            raise ValueError("crop must be 'gt', 'box' or 'full'")
        self.data_dir = Path(data_dir)
        self.names = table["image_name"].tolist()
        self.boxes = table[BOX_COLUMNS].to_numpy()
        self.crop = crop
        self.processor = processor

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.data_dir / self.names[i]) as img:
            image = img.convert("RGB")
        if self.crop in ("gt", "box"):
            image = crop_box(image, self.boxes[i])
        return self.processor(images=image, return_tensors="pt")["pixel_values"][0]


class FrozenImageEncoder:
    def __init__(self, name: str, device: str | None = None, fp16: bool = True):
        if name not in MODEL_IDS:
            raise ValueError(f"unknown encoder {name!r}; choose from {sorted(MODEL_IDS)}")
        self.name = name
        self.model_id = MODEL_IDS[name]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
        self.fp16 = bool(fp16 and self.device == "cuda")
        if self.fp16:
            self.model.half()
        self.processor = CLIPImageProcessor.from_pretrained(self.model_id)

    @torch.no_grad()
    def _encode(self, pixels: torch.Tensor) -> np.ndarray:
        """L2-normalised 512-d features of a batch of processed images."""
        pixels = pixels.to(self.device, dtype=self.model.dtype, non_blocking=True)
        # Same as CLIPModel.get_image_features in transformers 4.x (pooled CLS token ->
        # visual projection); written out because transformers 5 returns an output object.
        vision_out = self.model.vision_model(pixel_values=pixels)
        pooled = vision_out.pooler_output if hasattr(vision_out, "pooler_output") else vision_out[1]
        feats = self.model.visual_projection(pooled)
        if feats.shape[-1] != 512:
            raise RuntimeError(f"{self.model_id}: expected 512-d image features, got {feats.shape[-1]}")
        return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()

    def embed_images(self, images: list[Image.Image], batch_size: int = 64) -> np.ndarray:
        """Vectors for PIL images already in memory (e.g. the crops of one demo photo)."""
        chunks = []
        for start in range(0, len(images), batch_size):
            batch = [img.convert("RGB") for img in images[start : start + batch_size]]
            pixels = self.processor(images=batch, return_tensors="pt")["pixel_values"]
            chunks.append(self._encode(pixels))
        return np.concatenate(chunks).astype("float32")

    @torch.no_grad()
    def embed_table(
        self, data_dir: str | Path, table: pd.DataFrame, crop: str, batch_size: int = 128, num_workers: int = 4
    ) -> np.ndarray:
        dataset = ImageTableDataset(data_dir, table, crop, self.processor)
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=self.device == "cuda"
        )
        chunks = []
        done = 0
        for pixels in loader:
            chunks.append(self._encode(pixels))
            done += len(pixels)
            if done % (batch_size * 20) < batch_size or done == len(dataset):
                print(f"  {self.name}: {done}/{len(dataset)} images", flush=True)
        return np.concatenate(chunks).astype("float32")


def cached_embeddings(
    encoder: FrozenImageEncoder,
    data_dir: str | Path,
    table: pd.DataFrame,
    crop: str,
    cache_path: Path,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    """Load ``cache_path`` if it was built from the same image list, else compute and save it.

    The list is ``table["cache_key"]`` when present (image name + box), else the image names.
    """
    names_path = cache_path.with_suffix(".names.txt")
    names = table["cache_key" if "cache_key" in table else "image_name"].tolist()
    if cache_path.exists() and names_path.exists():
        if names_path.read_text(encoding="utf-8").splitlines() == names:
            print(f"  using cached {cache_path.name}")
            return np.load(cache_path)
    vectors = encoder.embed_table(data_dir, table, crop, batch_size=batch_size, num_workers=num_workers)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vectors)
    names_path.write_text("\n".join(names) + "\n", encoding="utf-8")
    return vectors
