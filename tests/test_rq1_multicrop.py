"""Multi-crop exact search and the RQ1 analysis script, on synthetic data only."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.retrieval.multicrop import max_pool_topk
from src.retrieval.search import topk_inner_product

ROOT = Path(__file__).resolve().parents[1]


def _unit(rows: np.ndarray) -> np.ndarray:
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype("float32")


def test_one_crop_per_image_matches_plain_search() -> None:
    rng = np.random.default_rng(0)
    g, q = _unit(rng.normal(size=(40, 8))), _unit(rng.normal(size=(25, 8)))
    s1, i1, _ = topk_inner_product(g, q, 5, use_faiss=False)
    s2, i2 = max_pool_topk(q, np.arange(25), g, np.arange(40), 5, chunk_images=7)
    np.testing.assert_allclose(s1, s2, atol=1e-6)
    assert (i1 == i2).all()


def test_max_over_crop_pairs_matches_brute_force() -> None:
    rng = np.random.default_rng(1)
    q_groups = np.array([0, 0, 1, 2, 2, 2])
    g_groups = np.array([0, 1, 1, 2, 3, 3, 3, 4])
    q, g = _unit(rng.normal(size=(6, 4))), _unit(rng.normal(size=(8, 4)))
    scores, idx = max_pool_topk(q, q_groups, g, g_groups, 3, chunk_images=2)
    sim = q @ g.T
    brute = np.full((3, 5), -np.inf)
    for a in range(6):
        for b in range(8):
            brute[q_groups[a], g_groups[b]] = max(brute[q_groups[a], g_groups[b]], sim[a, b])
    expected = np.argsort(-brute, axis=1, kind="stable")[:, :3]
    assert (idx == expected).all()
    np.testing.assert_allclose(scores, np.take_along_axis(brute, expected, axis=1), atol=1e-6)


def test_rejects_unsorted_groups() -> None:
    v = _unit(np.eye(3))
    with pytest.raises(ValueError, match="sorted"):
        max_pool_topk(v, np.array([1, 0, 1]), v, np.arange(3), 1)


def _write_listing(path: Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([str(len(rows)), header, *rows]) + "\n", encoding="utf-8")


def test_analysis_script_reproduces_saved_ranks(tmp_path: Path) -> None:
    """End to end on a tiny fake test split: rebuilt ranks equal the saved ones."""
    data = tmp_path / "data"
    pair_rows, box_rows = [], []
    for item in range(6):
        top = "TOPS" if item % 2 else "DRESSES"
        shop = [f"img/{top}/X/id_{item}/shop_0{s}.jpg" for s in range(1 + item % 3)]
        cons = [f"img/{top}/X/id_{item}/comsumer_0{c}.jpg" for c in range(2)]
        for c in cons:
            for s in shop:
                pair_rows.append(f"{c} {s} id_{item} test")
        for n in shop:
            box_rows.append(f"{n} 1 1 0 0 10 10")
        for n in cons:
            box_rows.append(f"{n} 3 2 0 0 10 10")
    _write_listing(data / "Eval" / "list_eval_partition.txt",
                   "image_pair_name_1 image_pair_name_2 item_id evaluation_status", pair_rows)
    _write_listing(data / "Anno" / "list_bbox_consumer2shop.txt",
                   "image_name clothes_type source_type x_1 y_1 x_2 y_2", box_rows)

    sys.path.insert(0, str(ROOT))
    from src.data.deepfashion import load_bboxes, load_eval_partition
    from src.eval.retrieval_metrics import first_hit_rank
    from src.retrieval.deepfashion_rq1 import build_test_tables

    queries, gallery = build_test_tables(load_eval_partition(data / "Eval" / "list_eval_partition.txt"),
                                         load_bboxes(data / "Anno" / "list_bbox_consumer2shop.txt"))
    out = tmp_path / "out"
    emb = out / "embeddings"
    emb.mkdir(parents=True)
    rng = np.random.default_rng(3)
    for name in ("clip", "fashionclip"):
        g, q = _unit(rng.normal(size=(len(gallery), 8))), _unit(rng.normal(size=(len(queries), 8)))
        np.save(emb / f"{name}_gt_gallery.npy", g)
        np.save(emb / f"{name}_gt_queries.npy", q)
        (emb / f"{name}_gt_gallery.names.txt").write_text("\n".join(gallery["image_name"]) + "\n", encoding="utf-8")
        (emb / f"{name}_gt_queries.names.txt").write_text("\n".join(queries["image_name"]) + "\n", encoding="utf-8")
        _, idx, _ = topk_inner_product(g, q, 5, use_faiss=False)
        np.save(out / f"{name}_gt_first_hit_rank.npy",
                first_hit_rank(gallery["item_id"].to_numpy()[idx], queries["item_id"].to_numpy()))

    subprocess.run([sys.executable, str(ROOT / "scripts" / "rq1_analysis.py"), "--data", str(data), "--out", str(out),
                    "--ks", "1", "5", "--n-boot", "50"], check=True, capture_output=True, text=True)
    report = json.loads((out / "rq1_analysis_gt.json").read_text(encoding="utf-8"))
    assert report["reproducibility"]["clip"]["rebuilt_ranks_equal_saved"] is True
    assert set(report["recall_by_top_category"]) == {"DRESSES", "TOPS"}
    assert sum(report["query_agreement"]["5"].values()) == len(queries)
    lo, hi = report["bootstrap_over_queries"]["clip"]["5"]
    assert lo <= report["recall_at_k"]["clip"]["5"] <= hi
