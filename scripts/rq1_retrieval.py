"""RQ1: CLIP vs FashionCLIP consumer-to-shop retrieval on the DeepFashion test split.

Queries = test consumer images, gallery = test shop images, item-level Recall@K
(hit if any shop image of the query's item is in the top K), exact FAISS IndexFlatIP.
Crops: ``gt`` = ground-truth boxes; ``det`` = Grounding DINO boxes on the queries with
the gallery unchanged (gt boxes); ``det_both`` = Grounding DINO boxes on queries and shop
images (``configs/rq1_detector.json``; run ``scripts/rq1_detect.py`` first). With several
boxes per image the pair score is the maximum over crop pairs (Section III.F).

Images are read from ``<data>/img/...`` (unpacked from the password-protected img.zip;
never commit images or the password). Embeddings and results go to ``--out``
(``outputs/`` is gitignored).

    python scripts/rq1_retrieval.py --data data/deepfashion --crop gt
    python scripts/rq1_retrieval.py --data data/deepfashion --crop gt --limit-queries 500   # quick trial
    python scripts/rq1_retrieval.py --data data/deepfashion --crop det
    python scripts/rq1_retrieval.py --data data/deepfashion --crop det_both
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.deepfashion import load_bboxes, load_eval_partition
from src.eval.retrieval_metrics import first_hit_rank, item_recall_at_k
from src.eval.runlog import write_run_log
from src.retrieval.deepfashion_rq1 import build_test_tables
from src.retrieval.detect import crop_table, load_detector_config, read_boxes
from src.retrieval.multicrop import max_pool_topk
from src.retrieval.search import topk_inner_product


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for module in ("numpy", "pandas", "torch", "transformers", "faiss", "PIL"):
        try:
            out[module] = __import__(module).__version__
        except Exception:  # noqa: BLE001 - optional modules
            out[module] = "not installed"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with img/, Anno/ and Eval/")
    ap.add_argument("--out", default="outputs/rq1")
    ap.add_argument("--encoders", nargs="+", default=["clip", "fashionclip"], choices=["clip", "fashionclip"])
    ap.add_argument("--crop", default="gt", choices=["gt", "full", "det", "det_both"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10, 20, 50])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit-queries", type=int, default=None, help="use only the first N queries (trial runs)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = load_eval_partition(data_dir / "Eval" / "list_eval_partition.txt")
    boxes = load_bboxes(data_dir / "Anno" / "list_bbox_consumer2shop.txt")
    queries, gallery = build_test_tables(pairs, boxes)
    trial = args.limit_queries is not None
    if trial:
        queries = queries.iloc[: args.limit_queries].reset_index(drop=True)
    print(f"queries={len(queries)}  gallery={len(gallery)}  items={gallery['item_id'].nunique()}")

    detector = None
    if args.crop in ("det", "det_both"):
        if trial:
            raise SystemExit("detector conditions are run on the full test split only")
        detector = load_detector_config()
        det_dir = out_dir / "detections"
        q_crops = crop_table(queries, read_boxes(det_dir / "queries_boxes.csv"))
        g_crops = crop_table(gallery, read_boxes(det_dir / "gallery_boxes.csv")) if args.crop == "det_both" else None
        print(f"query crops={len(q_crops)}" + (f"  gallery crops={len(g_crops)}" if g_crops is not None else ""))

    missing = [n for n in list(queries["image_name"][:20]) + list(gallery["image_name"][:20]) if not (data_dir / n).exists()]
    if missing:
        raise SystemExit(f"image not found: {data_dir / missing[0]}\nUnpack img.zip so that {data_dir / 'img'} exists.")

    from src.retrieval.embed import MODEL_IDS, FrozenImageEncoder, cached_embeddings  # torch needed from here on

    max_k = max(args.ks)
    gallery_items = gallery["item_id"].to_numpy()
    query_items = queries["item_id"].to_numpy()
    results: dict[str, object] = {}
    for name in args.encoders:
        print(f"[{name}] {MODEL_IDS[name]}")
        t0 = time.time()
        encoder = FrozenImageEncoder(name)
        emb_dir = out_dir / "embeddings"
        if detector is None:
            g = cached_embeddings(encoder, data_dir, gallery, args.crop, emb_dir / f"{name}_{args.crop}_gallery.npy",
                                  args.batch_size, args.num_workers)
            q_cache = emb_dir / (f"{name}_{args.crop}_queries.npy" if not trial else f"{name}_{args.crop}_queries_first{len(queries)}.npy")
            q = cached_embeddings(encoder, data_dir, queries, args.crop, q_cache, args.batch_size, args.num_workers)
            _, idx, backend = topk_inner_product(g, q, max_k)
        else:
            q = cached_embeddings(encoder, data_dir, q_crops, "box", emb_dir / f"{name}_det_queries.npy",
                                  args.batch_size, args.num_workers)
            if g_crops is None:  # det: gallery as in the gt condition
                g = cached_embeddings(encoder, data_dir, gallery, "gt", emb_dir / f"{name}_gt_gallery.npy",
                                      args.batch_size, args.num_workers)
                g_groups = np.arange(len(gallery))
            else:
                g = cached_embeddings(encoder, data_dir, g_crops, "box", emb_dir / f"{name}_det_gallery.npy",
                                      args.batch_size, args.num_workers)
                g_groups = g_crops["group"].to_numpy()
            _, idx = max_pool_topk(q, q_crops["group"].to_numpy(), g, g_groups, max_k)
            backend = "numpy-exact max over crop pairs"
        ranked_items = gallery_items[idx]
        recall = item_recall_at_k(ranked_items, query_items, args.ks)
        np.save(out_dir / f"{name}_{args.crop}_first_hit_rank{'_trial' if trial else ''}.npy",
                first_hit_rank(ranked_items, query_items))
        if not trial:
            np.save(out_dir / f"{name}_{args.crop}_top{max_k}_gallery_idx.npy", idx.astype("int32"))
        results[name] = {
            "model_id": MODEL_IDS[name],
            "device": encoder.device,
            "fp16": encoder.fp16,
            "search_backend": backend,
            "recall_at_k": {str(k): round(v, 4) for k, v in recall.items()},
            "seconds": round(time.time() - t0, 1),
        }
        print("  " + "  ".join(f"R@{k}={v:.4f}" for k, v in recall.items()))
        del encoder

    summary = {
        "task": "RQ1 DeepFashion consumer-to-shop, test split",
        "crop": args.crop,
        "trial": trial,
        "n_queries": int(len(queries)),
        "n_gallery_images": int(len(gallery)),
        "n_gallery_items": int(gallery["item_id"].nunique()),
        "hit_definition": "any shop image of the query's item in the top K images",
        "preprocessing": "each encoder's own CLIPImageProcessor (resize + centre crop 224 px); L2-normalised 512-d",
        "detector": detector,
        "results": results,
    }
    tag = f"{args.crop}{'_trial' if trial else ''}"
    (out_dir / f"rq1_results_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_run_log(
        out_dir / f"rq1_runlog_{tag}.json",
        config={**vars(args), "versions": _versions(), "detector": detector},
        seed=args.seed,
        metrics={k: v["recall_at_k"] for k, v in results.items()},
        cwd=_ROOT,
    )
    print(f"wrote {out_dir / f'rq1_results_{tag}.json'}")


if __name__ == "__main__":
    main()
