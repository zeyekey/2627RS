"""Street photo(s) -> top-K H&M articles (workstream B demo function).

Needs the H&M vector folder from ``notebooks/hm_item_vectors_kaggle.py`` (team-only
files, never committed) and the RQ1 requirements (torch, transformers). The detector
settings are the fixed RQ1 ones in ``configs/rq1_detector.json``.

    python scripts/photo_to_candidates.py --photo my_photo.jpg --vectors data/hm_vectors \\
        --articles data/hm/articles.csv --show 10

One JSON per photo is written to ``--out`` (default ``outputs/candidates``), in the
format of ``docs/rq1_result_schema.md``. Use only photos you may use: your own, or
DeepFashion images on this machine under the dataset agreement (never shared).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.retrieval.candidates import CatalogueIndex, photo_to_candidates, write_candidates  # noqa: E402
from src.retrieval.detect import load_detector_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", nargs="+", required=True, help="one or more image files")
    ap.add_argument("--vectors", required=True, help="folder with article_ids.npy, has_image.npy, <encoder>_vectors_fp16.npy")
    ap.add_argument("--encoder", default="fashionclip", choices=["fashionclip", "clip"])
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--out", default="outputs/candidates")
    ap.add_argument("--no-detector", action="store_true", help="search with the whole photo (no crops)")
    ap.add_argument("--crop-ids", type=int, nargs="+", help="search only these crops (shopper picks a garment)")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--articles", help="articles.csv, only to print readable names with --show")
    ap.add_argument("--show", type=int, default=0, help="print the top N candidates")
    args = ap.parse_args()

    from src.retrieval.embed import FrozenImageEncoder

    index = CatalogueIndex.load(args.vectors, args.encoder)
    print(f"index: {len(index):,} articles with an image ({index.source['n_without_image']} without)")
    encoder = FrozenImageEncoder(args.encoder, device=args.device)
    detector, config = None, None
    if not args.no_detector:
        from src.retrieval.detect import GroundingDinoDetector

        config = load_detector_config()
        detector = GroundingDinoDetector(config, device=args.device)

    names = None
    if args.show and args.articles:
        import pandas as pd

        cols = ["article_id", "prod_name", "product_type_name", "colour_group_name"]
        names = pd.read_csv(args.articles, dtype={"article_id": str}, usecols=cols)
        names["article_id"] = names["article_id"].str.zfill(10)
        names = names.set_index("article_id")

    for photo in args.photo:
        result = photo_to_candidates(
            photo,
            index=index,
            encoder=encoder,
            detector=detector,
            detector_config=config,
            k=args.k,
            crop_ids=args.crop_ids,
        )
        path = write_candidates(result, Path(args.out) / f"{Path(photo).stem}_{args.encoder}.json")
        crops = ", ".join(
            f"{c['crop_id']}:{c['label'] or 'whole photo'}" + ("" if c["fallback"] else f" ({c['score']})")
            for c in result["crops"]
        )
        print(f"\n{photo}: crops [{crops}] -> {path}")
        for cand in result["candidates"][: args.show]:
            extra = ""
            if names is not None and cand["article_id"] in names.index:
                row = names.loc[cand["article_id"]]
                extra = f"  {row['prod_name']} | {row['product_type_name']} | {row['colour_group_name']}"
            print(f"  {cand['rank']:>3}  {cand['article_id']}  {cand['visual_score']:.4f}  crop {cand['crop_id']}{extra}")


if __name__ == "__main__":
    main()
