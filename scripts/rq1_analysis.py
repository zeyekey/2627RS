"""RQ1 follow-up numbers from saved embeddings / rankings (no images, no GPU).

For one crop condition (``gt`` or ``det``) this script

1. rebuilds the rankings and checks that they reproduce the saved first-hit ranks
   (protocol item 7, repeated runs: the pipeline is deterministic, so a re-run must
   give identical ranks; for ``gt`` it also compares the independent 500-query trial run
   with the first 500 queries of the full run);
2. paired bootstrap 95% intervals for Recall@K of each encoder and of the difference
   (FashionCLIP - CLIP), over queries and, as a check, over items (clusters);
3. Recall@K by top-level category, by clothes type and by the number of shop images
   of the query's item;
4. query-level agreement of the two encoders (both hit / only one / neither);
5. beyond-accuracy numbers (protocol item 9): item coverage of the top-K lists and
   concentration of retrieved shop images (k-occurrence / hubness).

It writes numbers only; reading them is the team's job.

    python scripts/rq1_analysis.py --data data/deepfashion --crop gt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.deepfashion import load_bboxes, load_eval_partition
from src.eval.retrieval_metrics import first_hit_rank
from src.retrieval.deepfashion_rq1 import build_test_tables
from src.retrieval.search import topk_inner_product

ENCODERS = ("clip", "fashionclip")
CODE_FILES = (
    "scripts/rq1_retrieval.py",
    "scripts/rq1_analysis.py",
    "scripts/rq1_detect.py",
    "src/retrieval/deepfashion_rq1.py",
    "src/retrieval/embed.py",
    "src/retrieval/search.py",
    "src/retrieval/multicrop.py",
    "src/retrieval/detect.py",
    "src/eval/retrieval_metrics.py",
    "src/data/deepfashion.py",
)


def code_hashes() -> dict[str, str]:
    """SHA-256 of the RQ1 code files (stands in for the git commit when run outside git)."""
    out = {}
    for rel in CODE_FILES:
        path = _ROOT / rel
        if path.exists():
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def load_cache(emb_dir: Path, stem: str, expected_names: list[str]) -> np.ndarray:
    names = (emb_dir / f"{stem}.names.txt").read_text(encoding="utf-8").splitlines()
    if names != expected_names:
        raise SystemExit(f"{stem}: cached image list does not match the test table")
    return np.load(emb_dir / f"{stem}.npy")


def same_ranks(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(np.nan_to_num(a, posinf=-1), np.nan_to_num(b, posinf=-1)))


def bootstrap(
    hits: dict[str, np.ndarray], ks: list[int], n_boot: int, seed: int, clusters: np.ndarray | None = None
) -> dict[str, dict[str, list[float]]]:
    """Percentile 95% intervals of Recall@K per encoder and of the paired difference.

    ``hits[name]`` is a boolean ``(n_queries, len(ks))`` array. With ``clusters`` the
    resampling unit is the cluster (item) and recall is the ratio of resampled sums.
    The same resamples are used for both encoders (paired).
    """
    rng = np.random.default_rng(seed)
    names = list(hits)
    if clusters is None:
        units = {n: hits[n].astype("float64") for n in names}
        counts = np.ones(len(next(iter(hits.values()))))
    else:
        codes, inverse = np.unique(clusters, return_inverse=True)
        units = {}
        for n in names:
            sums = np.zeros((len(codes), len(ks)))
            np.add.at(sums, inverse, hits[n].astype("float64"))
            units[n] = sums
        counts = np.bincount(inverse).astype("float64")
    n_units = len(counts)
    draws = {n: np.empty((n_boot, len(ks))) for n in names}
    for b in range(n_boot):
        w = rng.multinomial(n_units, np.full(n_units, 1.0 / n_units)).astype("float64")
        denom = w @ counts
        for n in names:
            draws[n][b] = (w @ units[n]) / denom
    out: dict[str, dict[str, list[float]]] = {}
    for n in names:
        lo, hi = np.percentile(draws[n], [2.5, 97.5], axis=0)
        out[n] = {str(k): [round(float(l), 4), round(float(h), 4)] for k, l, h in zip(ks, lo, hi)}
    if len(names) == 2:
        diff = draws[names[1]] - draws[names[0]]
        lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)
        out[f"{names[1]}_minus_{names[0]}"] = {
            str(k): [round(float(l), 4), round(float(h), 4)] for k, l, h in zip(ks, lo, hi)
        }
    return out


def recall_by(groups: pd.Series, hits: dict[str, np.ndarray], ks: list[int]) -> dict[str, dict]:
    out = {}
    for value in sorted(groups.unique(), key=str):
        mask = (groups == value).to_numpy()
        out[str(value)] = {
            "n_queries": int(mask.sum()),
            **{n: {str(k): round(float(h[mask, j].mean()), 4) for j, k in enumerate(ks)} for n, h in hits.items()},
        }
    return out


def concentration(gallery_idx: np.ndarray, n_gallery: int, k: int) -> dict[str, float]:
    """How unevenly shop images appear in the top-k lists (k-occurrence N_k)."""
    occ = np.bincount(gallery_idx[:, :k].ravel(), minlength=n_gallery).astype("float64")
    mu, sd = occ.mean(), occ.std()
    top1 = np.sort(occ)[::-1][: max(1, n_gallery // 100)]
    return {
        "k": k,
        "never_retrieved_share": round(float(np.mean(occ == 0)), 4),
        "max_occurrence": int(occ.max()),
        "skewness": round(float(np.mean((occ - mu) ** 3) / sd**3), 3) if sd > 0 else 0.0,
        "top1pct_images_share_of_slots": round(float(top1.sum() / occ.sum()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/rq1")
    ap.add_argument("--crop", default="gt", choices=["gt", "det", "det_both"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10, 20, 50])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir, out_dir = Path(args.data), Path(args.out)
    emb_dir = out_dir / "embeddings"
    pairs = load_eval_partition(data_dir / "Eval" / "list_eval_partition.txt")
    boxes = load_bboxes(data_dir / "Anno" / "list_bbox_consumer2shop.txt")
    queries, gallery = build_test_tables(pairs, boxes)
    q_names, g_names = queries["image_name"].tolist(), gallery["image_name"].tolist()
    query_items = queries["item_id"].to_numpy()
    gallery_items = gallery["item_id"].to_numpy()
    max_k = max(args.ks)

    report: dict[str, object] = {
        "task": "RQ1 follow-up analysis, DeepFashion consumer-to-shop test split",
        "crop": args.crop,
        "n_queries": len(queries),
        "n_gallery_images": len(gallery),
        "n_gallery_items": int(gallery["item_id"].nunique()),
        "ks": args.ks,
        "bootstrap": {"n_boot": args.n_boot, "seed": args.seed, "interval": "percentile 95%"},
        "machine": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "code_sha256": code_hashes(),
    }

    hits: dict[str, np.ndarray] = {}
    gallery_idx: dict[str, np.ndarray] = {}
    repro: dict[str, object] = {}
    for name in ENCODERS:
        t0 = time.time()
        if args.crop == "gt":
            g = load_cache(emb_dir, f"{name}_gt_gallery", g_names)
            q = load_cache(emb_dir, f"{name}_gt_queries", q_names)
            _, idx, backend = topk_inner_product(g, q, max_k)
        else:
            idx = np.load(out_dir / f"{name}_{args.crop}_top{max_k}_gallery_idx.npy")
            backend = "saved ranking from rq1_retrieval.py"
        seconds = time.time() - t0
        first = first_hit_rank(gallery_items[idx], query_items)
        saved = np.load(out_dir / f"{name}_{args.crop}_first_hit_rank.npy")
        entry: dict[str, object] = {
            "search_backend": backend,
            "search_seconds_this_machine": round(seconds, 1),
            "rebuilt_ranks_equal_saved": same_ranks(first, saved),
            "n_rank_mismatches": int(np.sum(np.nan_to_num(first, posinf=-1) != np.nan_to_num(saved, posinf=-1))),
        }
        if args.crop == "gt":
            trial_path = out_dir / f"{name}_gt_first_hit_rank_trial.npy"
            trial_emb = emb_dir / f"{name}_gt_queries_first500.npy"
            if trial_path.exists():
                trial = np.load(trial_path)
                entry["trial_vs_full_first_n_queries"] = int(len(trial))
                entry["trial_ranks_equal_full_run"] = same_ranks(trial, saved[: len(trial)])
                entry["trial_rank_mismatches"] = int(
                    np.sum(np.nan_to_num(trial, posinf=-1) != np.nan_to_num(saved[: len(trial)], posinf=-1))
                )
            if trial_emb.exists():
                qt = np.load(trial_emb)
                entry["trial_vs_full_query_vectors_max_abs_diff"] = float(np.abs(qt - q[: len(qt)]).max())
        repro[name] = entry
        hits[name] = np.stack([first < k for k in args.ks], axis=1)
        gallery_idx[name] = idx

    report["reproducibility"] = repro
    report["recall_at_k"] = {n: {str(k): round(float(h[:, j].mean()), 4) for j, k in enumerate(args.ks)} for n, h in hits.items()}
    report["bootstrap_over_queries"] = bootstrap(hits, args.ks, args.n_boot, args.seed)
    report["bootstrap_over_items"] = bootstrap(hits, args.ks, args.n_boot, args.seed, clusters=query_items)

    parts = queries["image_name"].str.split("/")
    shop_counts = gallery.groupby("item_id").size()
    n_shop = queries["item_id"].map(shop_counts).fillna(0).astype(int)
    report["recall_by_top_category"] = recall_by(parts.str[1], hits, args.ks)
    report["recall_by_clothes_type"] = recall_by(
        queries["clothes_type"].map({1: "upper", 2: "lower", 3: "full"}).fillna("other"), hits, args.ks
    )
    report["recall_by_shop_images_per_item"] = recall_by(n_shop.clip(upper=4).map(lambda v: "4+" if v >= 4 else str(v)), hits, args.ks)

    a, b = ENCODERS
    agreement = {}
    for j, k in enumerate(args.ks):
        ha, hb = hits[a][:, j], hits[b][:, j]
        agreement[str(k)] = {
            "both": int(np.sum(ha & hb)),
            f"only_{b}": int(np.sum(~ha & hb)),
            f"only_{a}": int(np.sum(ha & ~hb)),
            "neither": int(np.sum(~ha & ~hb)),
        }
    report["query_agreement"] = agreement

    beyond = {}
    n_items = gallery["item_id"].nunique()
    for name in ENCODERS:
        items_k = {}
        for k in args.ks:
            retrieved = np.unique(gallery_items[gallery_idx[name][:, :k]])
            items_k[str(k)] = round(len(retrieved) / n_items, 4)
        beyond[name] = {
            "item_coverage_at_k": items_k,
            "shop_image_concentration_at_10": concentration(gallery_idx[name], len(gallery), 10),
        }
    report["beyond_accuracy"] = beyond

    out_path = out_dir / f"rq1_analysis_{args.crop}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"reproducibility": repro, "recall_at_k": report["recall_at_k"]}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
