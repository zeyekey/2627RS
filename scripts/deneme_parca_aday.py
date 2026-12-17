"""DENEME (degerlendirilmedi): her kiyafet parcasi icin ayri H&M aday listesi.

``photo_to_candidates.py`` kopyasidir; degerlendirilen fonksiyona dokunmaz. Her fotografta
dedektorun buldugu her parca icin ``photo_to_candidates(..., crop_ids=[parca])`` ayri ayri
cagrilir ve her parcanin kendi ilk K adayi yazilir. RQ1'de olculen ayar tek listedir
(parcalar uzerinden max); parca basina dedektor kutusuyla arama ayri bir kosul olarak
olculmedi. Bu ciktilari ekipte tartismak icin kullan, rapora sonuc olarak koyma.

    python scripts/deneme_parca_aday.py --photo data/fotolar/a.jpg --vectors data/hm_vectors --show 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.retrieval.candidates import CatalogueIndex, photo_to_candidates  # noqa: E402

SCHEMA = "photo_to_candidates_per_garment/deneme"
NOTE = "DENEME - degerlendirilmedi: parca basina liste (dedektor kutusu, tek parca). RQ1'de olculen ayar tek listedir."


def per_garment_candidates(photo, *, index, encoder, detector=None, detector_config=None, k=100):
    """One candidate list per detected garment; built only from the evaluated photo_to_candidates."""
    first = photo_to_candidates(photo, index=index, encoder=encoder, detector=detector, detector_config=detector_config, k=k)
    lists = []
    for crop in first["crops"]:
        one = photo_to_candidates(
            photo, index=index, encoder=encoder, detector=detector,
            detector_config=detector_config, k=k, crop_ids=[crop["crop_id"]],
        )
        if one["crops"] != first["crops"]:
            raise RuntimeError("detector returned different crops on the same photo")
        lists.append({**{key: crop[key] for key in ("crop_id", "label", "score", "box", "fallback")}, "candidates": one["candidates"]})
    out = {key: first[key] for key in ("photo", "image_size", "created_utc", "encoder", "encoder_model_id", "detector", "crops", "index")}
    return {"schema": SCHEMA, "note": NOTE, **out, "k": k, "lists": lists}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", nargs="+", required=True)
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--encoder", default="fashionclip", choices=["fashionclip", "clip"])
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--out", default="outputs/candidates_parca")
    ap.add_argument("--device", default=None)
    ap.add_argument("--show", type=int, default=10)
    args = ap.parse_args()

    from src.retrieval.detect import GroundingDinoDetector, load_detector_config
    from src.retrieval.embed import FrozenImageEncoder

    index = CatalogueIndex.load(args.vectors, args.encoder)
    encoder = FrozenImageEncoder(args.encoder, device=args.device)
    config = load_detector_config()
    detector = GroundingDinoDetector(config, device=args.device)
    print(NOTE)
    for photo in args.photo:
        result = per_garment_candidates(photo, index=index, encoder=encoder, detector=detector, detector_config=config, k=args.k)
        path = Path(args.out) / f"{Path(photo).stem}_{args.encoder}_parca.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\n{photo} -> {path}")
        for lst in result["lists"]:
            print(f"  parca {lst['crop_id']}: {lst['label'] or 'whole photo'}")
            for cand in lst["candidates"][: args.show]:
                print(f"    {cand['rank']:>3}  {cand['article_id']}  {cand['visual_score']:.4f}")


if __name__ == "__main__":
    main()
