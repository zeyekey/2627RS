# %% [markdown]
# # H&M item image vectors — CLIP ViT-B/32 and FashionCLIP (workstream B, Dec 14 milestone)
#
# Runs **on Kaggle**, where the H&M competition images already are (about 105K JPEGs, too
# large to download to a laptop). Settings on Kaggle:
#
# * *Add Input* → competition **H&M Personalized Fashion Recommendations**
# * *Accelerator* → GPU (whichever Kaggle offers, e.g. T4)
# * *Internet* → **On** (to download the two encoders from Hugging Face; needs a phone-verified account)
#
# What it does, with the same encoder code as `src/retrieval/embed.py` (RQ1):
#
# 1. every row of `articles.csv` gets a 512-d L2-normalised vector from **both** encoders
#    (whole catalogue image, each encoder's own image processor, fp16 on GPU);
# 2. articles without an image get a zero vector and `has_image = 0` (Section III, P9);
# 3. checks that an exact inner-product index answers queries (Dec 14 done-criterion).
#
# Output in `/kaggle/working/hm_vectors/` (download from the *Output* tab, about 230 MB):
# `article_ids.npy`, `has_image.npy`, `clip_vectors_fp16.npy`, `fashionclip_vectors_fp16.npy`,
# `manifest.json`. The vectors come from H&M images: share them only inside the team
# (Drive or a private Kaggle dataset), never in the public GitHub repository.
#
# Used by workstream A (VBPR visual term) and by `scripts/photo_to_candidates.py`
# (`--vectors` = the downloaded `hm_vectors` folder; `CatalogueIndex.load` checks the
# SHA-256 values in `manifest.json` and skips articles without an image).

# %%
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPImageProcessor, CLIPModel

def find_input(name="articles.csv", root=Path("/kaggle/input")):
    """Folder of the attached H&M competition data.

    Kaggle has mounted competition data both at /kaggle/input/<slug> and in deeper
    folders, so look a few levels down instead of hard-coding one path. Set HM_INPUT to
    override.
    """
    if os.environ.get("HM_INPUT"):
        return Path(os.environ["HM_INPUT"])
    for depth in range(1, 5):
        hits = sorted(root.glob("/".join(["*"] * depth) + "/" + name))
        if hits:
            if len(hits) > 1:
                print("several", name, "files found, using the first:", [str(h) for h in hits])
            return hits[0].parent
    raise FileNotFoundError(f"no {name} under {root}; attach the H&M competition data (Add Input)")


INPUT = find_input()
print("H&M data folder:", INPUT)
OUT = Path("/kaggle/working/hm_vectors")
OUT.mkdir(parents=True, exist_ok=True)
MODEL_IDS = {"clip": "openai/clip-vit-base-patch32", "fashionclip": "patrickjohncyh/fashion-clip"}
BATCH_SIZE, NUM_WORKERS, SEED = 128, 4, 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "", "torch", torch.__version__,
      "transformers", transformers.__version__)

# %% Catalogue and image paths
articles = pd.read_csv(INPUT / "articles.csv", dtype={"article_id": str})
articles["article_id"] = articles["article_id"].str.zfill(10)
articles = articles.sort_values("article_id").reset_index(drop=True)
paths = [INPUT / "images" / a[:3] / f"{a}.jpg" for a in articles["article_id"]]
has_image = np.array([p.exists() for p in paths])
print(f"articles: {len(articles):,}  with image: {has_image.sum():,}  without image: {(~has_image).sum():,}")

# %% Encoders (same as src/retrieval/embed.py)
models, processors = {}, {}
for name, model_id in MODEL_IDS.items():
    model = CLIPModel.from_pretrained(model_id).to(DEVICE).eval()
    if DEVICE == "cuda":
        model.half()
    models[name] = model
    processors[name] = CLIPImageProcessor.from_pretrained(model_id)

same_processing = processors["clip"].to_dict() == processors["fashionclip"].to_dict()
print("identical image processors:", same_processing)


class CatalogueImages(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as img:
            image = img.convert("RGB")
        out = {}
        for name in (["clip"] if same_processing else MODEL_IDS):
            out[name] = processors[name](images=image, return_tensors="pt")["pixel_values"][0]
        return out


@torch.no_grad()
def encode(model, pixels):
    pixels = pixels.to(DEVICE, dtype=model.dtype, non_blocking=True)
    vision_out = model.vision_model(pixel_values=pixels)
    pooled = vision_out.pooler_output if hasattr(vision_out, "pooler_output") else vision_out[1]
    feats = model.visual_projection(pooled)
    assert feats.shape[-1] == 512, feats.shape
    return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()


# %% Embed every catalogue image once with both encoders
image_rows = np.flatnonzero(has_image)
loader = DataLoader(CatalogueImages([paths[i] for i in image_rows]), batch_size=BATCH_SIZE,
                    num_workers=NUM_WORKERS, pin_memory=DEVICE == "cuda")
vectors = {name: np.zeros((len(articles), 512), dtype="float32") for name in MODEL_IDS}
t0, done = time.time(), 0
for batch in loader:
    rows = image_rows[done : done + len(next(iter(batch.values())))]
    for name, model in models.items():
        vectors[name][rows] = encode(model, batch["clip" if same_processing else name])
    done += len(rows)
    if done % (BATCH_SIZE * 50) < BATCH_SIZE or done == len(image_rows):
        rate = done / (time.time() - t0)
        print(f"{done:,}/{len(image_rows):,}  {rate:.0f} img/s  ~{(len(image_rows) - done) / rate / 60:.0f} min left")
seconds = time.time() - t0

# %% Save
np.save(OUT / "article_ids.npy", articles["article_id"].astype("int64").to_numpy())
np.save(OUT / "has_image.npy", has_image)
for name, v in vectors.items():
    np.save(OUT / f"{name}_vectors_fp16.npy", v.astype("float16"))

# %% Checks: norms, and an exact inner-product index answers queries
def topk(gallery, queries, k):
    sims = torch.from_numpy(queries).to(DEVICE) @ torch.from_numpy(gallery).to(DEVICE).T
    scores, idx = sims.topk(k, dim=1)
    return scores.cpu().numpy(), idx.cpu().numpy()


rng = np.random.default_rng(SEED)
probe = rng.choice(image_rows, size=1000, replace=False)
product = articles["product_code"].to_numpy()
checks = {}
for name, v in vectors.items():
    g = v.astype("float16").astype("float32")  # check what was saved
    norms = np.linalg.norm(g[has_image], axis=1)
    scores, idx = topk(g, g[probe], 6)
    neighbours = idx[:, 1:]
    checks[name] = {
        "norm_min_max": [round(float(norms.min()), 4), round(float(norms.max()), 4)],
        "zero_vectors_for_missing_images": bool(np.all(g[~has_image] == 0)),
        "self_is_top1_share": round(float(np.mean(idx[:, 0] == probe)), 4),
        "top5_neighbours_same_product_code_share": round(float(np.mean(product[neighbours] == product[probe][:, None])), 4),
    }
print(json.dumps(checks, indent=2))

# one readable example query
q = probe[0]
cols = ["article_id", "prod_name", "product_type_name", "colour_group_name"]
print("query:", articles.loc[q, cols].to_dict())
for name, v in vectors.items():
    _, idx = topk(v, v[[q]], 6)
    print(f"\n{name} top-5 neighbours:")
    print(articles.loc[idx[0, 1:], cols].to_string(index=False))

# %% Manifest (what produced these files)
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


manifest = {
    "task": "H&M catalogue image vectors for RQ2 (VBPR visual term) and the demo",
    "input_folder": str(INPUT),
    "n_articles": int(len(articles)),
    "n_with_image": int(has_image.sum()),
    "n_without_image": int((~has_image).sum()),
    "row_order": "articles.csv sorted by article_id; same order in every .npy",
    "missing_images": "zero vector (VBPR uses v_i = 0); leave these rows out of the visual index (use has_image)",
    "models": MODEL_IDS,
    "preprocessing": "whole catalogue image, each encoder's own CLIPImageProcessor (224 px), pooled CLS -> visual_projection, L2-normalised; stored as float16",
    "identical_image_processors": bool(same_processing),
    "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
    "fp16_inference": DEVICE == "cuda",
    "seconds": round(seconds, 1),
    "checks": checks,
    "check_seed": SEED,
    "versions": {"python": platform.python_version(), "torch": torch.__version__,
                 "transformers": transformers.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    "sha256": {p.name: sha256(p) for p in sorted(OUT.glob("*.npy"))},
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: manifest[k] for k in ("n_articles", "n_with_image", "n_without_image", "seconds")}, indent=2))
print(sorted(os.listdir(OUT)))
