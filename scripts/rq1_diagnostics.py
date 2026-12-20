"""RQ1 diagnostic breakdowns from saved rankings and detector boxes (no images, no GPU).

Numbers only; reading them is the team's job. Every breakdown uses the saved
first-hit ranks of ``scripts/rq1_retrieval.py`` (``outputs/rq1/*_first_hit_rank.npy``),
the detector boxes of ``scripts/rq1_detect.py`` and the DeepFashion test tables.

1. Recall@10 of queries with and without a detector box (``det``, ``det_both``; ``gt``
   on the same queries for reference).
2. Recall@10 by the IoU of the closest detector box (largest IoU among the kept
   boxes) with the ground-truth box.
3. Recall@10 by whether every shop image of the query's item has a detector box.
   Breakdowns 1-3 are given for all three crop conditions on the same query groups.
4. ``gt``: for queries missed at K = 10, whether the top-1 shop image belongs to an
   item of the same sub-category / top category / clothes type as the query.
5. ``gt``: the 1% of shop images with the largest N10 (hubs): top-category shares
   against the gallery, and overlap of the two encoders' hub sets.
6. Query boxes by top category: share without a box, share whose closest box has
   IoU < 0.5, and share whose closest box is partial (at least 90% of the box lies
   inside the ground-truth box and the box covers at most 60% of its area).

Each Recall@10 comes with a 95% percentile bootstrap interval over the queries of
that group (1,000 resamples, seed 42).

    python scripts/rq1_diagnostics.py --data data/deepfashion
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.deepfashion import load_bboxes, load_eval_partition
from src.retrieval.deepfashion_rq1 import build_test_tables
from src.retrieval.search import topk_inner_product

ENCODERS = ("clip", "fashionclip")
K = 10


def load_cache(emb_dir: Path, stem: str, expected: list[str]) -> np.ndarray:
    names = (emb_dir / f"{stem}.names.txt").read_text(encoding="utf-8").splitlines()
    if names != expected:
        raise ValueError(f"{stem}: cached names do not match the test table")
    return np.load(emb_dir / f"{stem}.npy").astype("float32")


def ci(hit: np.ndarray, n_boot: int, seed: int) -> list[float]:
    if hit.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = hit[rng.integers(0, hit.size, hit.size)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def group_recall(groups: pd.Series, hits: dict[str, np.ndarray], n_boot: int, seed: int) -> dict:
    out: dict[str, dict] = {}
    for g in sorted(groups.dropna().unique(), key=str):
        mask = (groups == g).to_numpy()
        entry: dict[str, object] = {"n_queries": int(mask.sum())}
        for name, h in hits.items():
            entry[name] = {
                "recall_at_10": round(float(h[mask].mean()), 4),
                "recall_at_10_3dp": f"{h[mask].mean():.3f}",
                "ci95": ci(h[mask], n_boot, seed),
            }
        out[str(g)] = entry
    return out


def iou_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, 0], b[:, 0])
    y1 = np.maximum(a[:, 1], b[:, 1])
    x2 = np.minimum(a[:, 2], b[:, 2])
    y2 = np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: np.clip(r[:, 2] - r[:, 0], 0, None) * np.clip(r[:, 3] - r[:, 1], 0, None)
    union = area(a) + area(b) - inter
    return np.where(union > 0, inter / union, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/rq1")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir, out_dir = Path(args.data), Path(args.out)
    pairs = load_eval_partition(data_dir / "Eval" / "list_eval_partition.txt")
    boxes = load_bboxes(data_dir / "Anno" / "list_bbox_consumer2shop.txt")
    queries, gallery = build_test_tables(pairs, boxes)
    q_items = queries["item_id"].to_numpy()
    g_items = gallery["item_id"].to_numpy()

    hits = {}
    for cond in ("gt", "det", "det_both"):
        for name in ENCODERS:
            rank = np.load(out_dir / f"{name}_{cond}_first_hit_rank.npy")
            if rank.shape[0] != len(queries):
                raise ValueError(f"{name}_{cond}: rank array does not match the query table")
            hits[(cond, name)] = rank < K

    def pick(cond: str) -> dict[str, np.ndarray]:
        return {name: hits[(cond, name)] for name in ENCODERS}

    report: dict[str, object] = {
        "task": "RQ1 diagnostic breakdowns, DeepFashion consumer-to-shop test split",
        "k": K,
        "n_queries": len(queries),
        "n_gallery_images": len(gallery),
        "bootstrap": {"n_boot": args.n_boot, "seed": args.seed, "interval": "percentile 95%, over the queries of each group"},
    }

    # 1-2. query-side detector boxes
    qb = pd.read_csv(out_dir / "detections" / "queries_boxes.csv")
    qb = qb[qb["image_name"].isin(set(queries["image_name"]))]
    real = qb[qb["fallback"] == 0].merge(
        queries[["image_name", "x_1", "y_1", "x_2", "y_2"]], on="image_name", suffixes=("", "_gt")
    )
    det_xy = real[["x_1", "y_1", "x_2", "y_2"]].to_numpy(float)
    gt_xy = real[["x_1_gt", "y_1_gt", "x_2_gt", "y_2_gt"]].to_numpy(float)
    real["iou"] = iou_rows(det_xy, gt_xy)
    inter = np.clip(np.minimum(det_xy[:, 2], gt_xy[:, 2]) - np.maximum(det_xy[:, 0], gt_xy[:, 0]), 0, None) * np.clip(
        np.minimum(det_xy[:, 3], gt_xy[:, 3]) - np.maximum(det_xy[:, 1], gt_xy[:, 1]), 0, None
    )
    det_area = (det_xy[:, 2] - det_xy[:, 0]) * (det_xy[:, 3] - det_xy[:, 1])
    gt_area = (gt_xy[:, 2] - gt_xy[:, 0]) * (gt_xy[:, 3] - gt_xy[:, 1])
    real["partial"] = (inter / np.maximum(det_area, 1e-9) >= 0.9) & (det_area / np.maximum(gt_area, 1e-9) <= 0.6)
    best_iou = queries["image_name"].map(real.groupby("image_name")["iou"].max())
    has_box = best_iou.notna()
    box_group = has_box.map({True: "box", False: "no box (whole image)"})
    report["query_box_status"] = {
        cond: group_recall(box_group, pick(cond), args.n_boot, args.seed) for cond in ("gt", "det", "det_both")
    }
    bucket = pd.cut(
        best_iou, bins=[0.0, 0.5, 0.7, 1.0 + 1e-9], right=False, labels=["IoU < 0.5", "0.5 <= IoU < 0.7", "IoU >= 0.7"]
    )
    bucket = bucket.astype(object).where(has_box, "no box (whole image)")
    report["closest_box_iou"] = {
        cond: group_recall(bucket, pick(cond), args.n_boot, args.seed) for cond in ("gt", "det", "det_both")
    }

    # 6. query boxes by top category
    closest = real.loc[real.groupby("image_name")["iou"].idxmax()].set_index("image_name")
    qcat = queries.set_index("image_name")
    qcat = qcat.assign(top=qcat.index.str.split("/").str[1]).join(closest[["iou", "partial"]])
    qcat["no_box"] = qcat["iou"].isna()
    qcat["iou_lt_05"] = qcat["iou"] < 0.5
    qcat["partial"] = qcat["partial"].fillna(False).astype(bool)
    qcat["partial_and_iou_lt_05"] = qcat["partial"] & qcat["iou_lt_05"]
    cols = ["no_box", "iou_lt_05", "partial", "partial_and_iou_lt_05"]
    by_cat = {
        top: {"n_queries": int(len(grp)), **{c: round(float(grp[c].mean()), 4) for c in cols}}
        for top, grp in qcat.groupby("top")
    }
    by_cat["ALL"] = {"n_queries": int(len(qcat)), **{c: round(float(qcat[c].mean()), 4) for c in cols}}
    report["query_boxes_by_top_category"] = {
        "partial_box": "closest box (largest IoU) lies at least 90% inside the ground-truth box and covers at most 60% of its area",
        "shares": by_cat,
    }

    # 3. gallery-side detector boxes (det_both)
    gb = pd.read_csv(out_dir / "detections" / "gallery_boxes.csv")
    g_boxed = gb[gb["fallback"] == 0]["image_name"].unique()
    gallery["has_box"] = gallery["image_name"].isin(set(g_boxed))
    item_all_boxed = gallery.groupby("item_id")["has_box"].all()
    item_group = queries["item_id"].map(item_all_boxed).map(
        {True: "all shop images boxed", False: "at least one shop image not boxed"}
    )
    report["gallery_box_status_of_query_item"] = {
        cond: group_recall(item_group, pick(cond), args.n_boot, args.seed) for cond in ("gt", "det", "det_both")
    }

    # 4-5. gt rankings: category of the top-1 image on misses, and hubs
    parts_q = queries["image_name"].str.split("/")
    parts_g = gallery["image_name"].str.split("/")
    q_sub, q_top = parts_q.str[2].to_numpy(), parts_q.str[1].to_numpy()
    g_sub, g_top = parts_g.str[2].to_numpy(), parts_g.str[1].to_numpy()
    q_type, g_type = queries["clothes_type"].to_numpy(), gallery["clothes_type"].to_numpy()
    q_names, g_names = queries["image_name"].tolist(), gallery["image_name"].tolist()
    emb_dir = out_dir / "embeddings"

    misses: dict[str, object] = {}
    hubs: dict[str, object] = {}
    hub_sets: dict[str, set[int]] = {}
    n_hub = int(round(0.01 * len(gallery)))
    gallery_top_share = pd.Series(g_top).value_counts(normalize=True).round(4).to_dict()
    for name in ENCODERS:
        g = load_cache(emb_dir, f"{name}_gt_gallery", g_names)
        q = load_cache(emb_dir, f"{name}_gt_queries", q_names)
        _, idx, backend = topk_inner_product(g, q, K)
        rank = np.load(out_dir / f"{name}_gt_first_hit_rank.npy")
        rebuilt = np.where((g_items[idx] == q_items[:, None]).any(axis=1), (g_items[idx] == q_items[:, None]).argmax(axis=1), np.inf)
        top1 = idx[:, 0]
        miss = ~(rank < K)
        misses[name] = {
            "search_backend": backend,
            "rebuilt_top10_hits_equal_saved": bool(np.array_equal(rebuilt < K, rank < K)),
            "n_misses_at_10": int(miss.sum()),
            "top1_same_sub_category": round(float((g_sub[top1] == q_sub)[miss].mean()), 4),
            "top1_same_top_category": round(float((g_top[top1] == q_top)[miss].mean()), 4),
            "top1_same_clothes_type": round(float((g_type[top1] == q_type)[miss].mean()), 4),
        }
        n10 = np.bincount(idx.ravel(), minlength=len(gallery))
        order = np.argsort(-n10, kind="stable")[:n_hub]
        hub_sets[name] = set(order.tolist())
        hubs[name] = {
            "n_hub_images": n_hub,
            "min_n10_in_hub_set": int(n10[order].min()),
            "hub_top_category_share": pd.Series(g_top[order]).value_counts(normalize=True).round(4).to_dict(),
            "hub_share_with_detector_box": round(float(gallery["has_box"].to_numpy()[order].mean()), 4),
        }
    a, b = ENCODERS
    hubs["overlap_of_hub_sets"] = len(hub_sets[a] & hub_sets[b])
    hubs["gallery_top_category_share"] = gallery_top_share
    hubs["gallery_share_with_detector_box"] = round(float(gallery["has_box"].mean()), 4)
    report["gt_misses_top1_category"] = misses
    report["gt_hubs_top1pct_n10"] = hubs

    half = [
        (e[n]["ci95"][1] - e[n]["ci95"][0]) / 2
        for key in ("query_box_status", "closest_box_iou", "gallery_box_status_of_query_item")
        for cond in report[key].values()
        for e in cond.values()
        for n in ENCODERS
    ]
    report["max_ci95_half_width_of_group_recalls"] = round(float(max(half)), 4)

    out_path = out_dir / "rq1_diagnostics.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
