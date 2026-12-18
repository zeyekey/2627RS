"""Build a labelled catalogue-neighbour stand-in for the personal cascade demo.

This is NOT a street photo. It ranks FashionCLIP neighbours of one catalogue
article so ``scripts/hybrid_demo.py`` can be exercised without a photo query.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.hybrid import format_article_id
from src.models.visual import load_visual_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--seed-article", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()

    visual = load_visual_features(args.vectors)
    ids = visual.article_ids.astype(np.int64)
    where = np.where(ids == int(args.seed_article))[0]
    if where.size == 0:
        raise SystemExit(f"seed article {args.seed_article} not in vector catalogue")
    seed = int(where[0])
    query = visual.vectors[seed]
    if not np.any(query):
        raise SystemExit(f"seed article {args.seed_article} has a zero vector")

    scores = visual.vectors @ query
    order = np.argpartition(-scores, min(args.n, len(scores) - 1))[: args.n]
    order = order[np.argsort(-scores[order])]
    candidates = []
    for rank, index in enumerate(order, start=1):
        candidates.append(
            {
                "article_id": format_article_id(int(ids[index])),
                "visual_score": float(scores[index]),
                "rank": rank,
            }
        )
    payload = {
        "schema": "catalogue_neighbour_standin/v1",
        "note": (
            "Not a street photo. Catalogue neighbour list of a seed article "
            "for the personal cascade demo only."
        ),
        "seed_article_id": format_article_id(int(args.seed_article)),
        "encoder": visual.source.get("encoder", "fashionclip"),
        "candidates": candidates,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
