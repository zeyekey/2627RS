"""Kaggle viewer: show H&M candidate lists with product images and names (workstream B, review aid).

Reads the JSON files written by ``scripts/photo_to_candidates.py`` (one list per photo,
schema ``photo_to_candidates/v1``) or by ``scripts/deneme_parca_aday.py`` (one list per
garment, experiment only). The JSON files hold article ids, scores and crop boxes; the
shoppers' photos themselves are not needed and should not be uploaded.

On Kaggle: attach the H&M competition data and a private dataset with the JSON files,
paste this file into one cell (or ``%run`` it), and run. One grid per photo and encoder
is shown and saved to ``/kaggle/working/candidate_grids/``. The grids contain H&M
product images: keep the notebook private and share it only with the team.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

TOP_N = 10
OUT = Path("/kaggle/working/candidate_grids")


def find_hm_folder() -> Path:
    for depth in ("*", "*/*", "*/*/*"):
        hits = glob.glob(f"/kaggle/input/{depth}/articles.csv")
        if hits:
            return Path(hits[0]).parent
    raise FileNotFoundError("attach the H&M competition data (articles.csv not found under /kaggle/input)")


def find_candidate_files(hm_folder: Path) -> list[Path]:
    files = []
    for depth in ("*", "*/*", "*/*/*", "*/*/*/*"):
        files += [Path(p) for p in glob.glob(f"/kaggle/input/{depth}/*.json")]
    return sorted(p for p in set(files) if hm_folder not in p.parents)


def rows_of(result: dict) -> list[tuple[str, list[str]]]:
    """(row title, article ids) for one JSON file of either schema."""
    if "lists" in result:  # per-garment experiment
        return [
            (f"crop {lst['crop_id']}: {lst['label'] or 'whole photo'}", [c["article_id"] for c in lst["candidates"][:TOP_N]])
            for lst in result["lists"]
        ]
    return [("one list (max over crops)", [c["article_id"] for c in result["candidates"][:TOP_N]])]


def main() -> None:
    hm = find_hm_folder()
    files = find_candidate_files(hm)
    print("H&M data folder:", hm)
    print("candidate files:", len(files))
    art = pd.read_csv(
        hm / "articles.csv",
        dtype={"article_id": str},
        usecols=["article_id", "prod_name", "product_type_name", "colour_group_name"],
    )
    art["article_id"] = art["article_id"].str.zfill(10)
    art = art.set_index("article_id")
    OUT.mkdir(parents=True, exist_ok=True)

    for n, path in enumerate(files, 1):
        result = json.loads(path.read_text(encoding="utf-8"))
        rows = rows_of(result)
        title = f"{Path(result['photo']).stem} | {result['encoder']} | {result.get('schema', '')}"
        fig, axes = plt.subplots(len(rows), TOP_N, figsize=(2.2 * TOP_N, 4.4 * len(rows)), squeeze=False)
        for r, (row_title, ids) in enumerate(rows):
            for c in range(TOP_N):
                ax = axes[r][c]
                ax.axis("off")
                if c >= len(ids):
                    continue
                aid = ids[c]
                image = hm / "images" / aid[:3] / f"{aid}.jpg"
                if image.exists():
                    ax.imshow(Image.open(image).convert("RGB"))
                if aid in art.index:
                    a = art.loc[aid]
                    ax.set_title(f"{c + 1}. {a.prod_name[:16]}\n{a.product_type_name}\n{a.colour_group_name}", fontsize=8)
            axes[r][0].text(-0.15, 0.5, row_title, transform=axes[r][0].transAxes, rotation=90, va="center", ha="right")
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fig.savefig(OUT / f"{n:02d}_{path.stem}.png", dpi=70)
        plt.show()
        for row_title, ids in rows:
            print(f"\n## {title} | {row_title}")
            for k, aid in enumerate(ids, 1):
                if aid in art.index:
                    a = art.loc[aid]
                    print(f"{k:>2} {a.product_type_name[:12]:12} {a.colour_group_name[:12]:12} {a.prod_name[:14]}")


if __name__ == "__main__":
    main()
