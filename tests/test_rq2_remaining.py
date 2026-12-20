"""Checks for the RQ2 pieces that were not on any branch yet."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.split import load_split_config
from src.data.transactions import load_transactions
from src.eval.metrics import exposure_gini
from src.models.hybrid import cascade_rerank, weighted_rerank
from src.models.popularity import PopularityRecommender
from src.models.repurchase import RepurchaseRecommender
from src.models.tuning import vbpr_full_grid, vbpr_param_grid
from src.models.visual import VisualFeatures
from src.models.vbpr import VBPRRecommender

ROOT = Path(__file__).resolve().parents[1]


def _toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t_dat": pd.to_datetime(
                ["2020-09-01", "2020-09-02", "2020-09-07", "2020-09-07", "2020-09-08"]
            ),
            "customer_id": ["u1", "u1", "u2", "u2", "u3"],
            "article_id": [10, 20, 10, 10, 30],
        }
    )


def test_frozen_split_keeps_the_locked_cold_rules() -> None:
    config = load_split_config(ROOT / "configs" / "split_config.json")
    assert config["cold_item_max_train_purchases"] == 0
    assert config["cold_user_rule"] == "zero_fit_purchases"


def test_loader_drops_the_reserved_week(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "t_dat": ["2020-09-08", "2020-09-09", "2020-09-15", "2020-09-16", "2020-09-22"],
            "customer_id": ["a", "b", "c", "d", "e"],
            "article_id": [1, 2, 3, 4, 5],
        }
    )
    path = tmp_path / "transactions_train.csv"
    frame.to_csv(path, index=False)
    loaded = load_transactions(path, exclude_from=date(2020, 9, 16), chunksize=2)
    assert loaded["article_id"].tolist() == [1, 2, 3]
    assert loaded["t_dat"].max() < pd.Timestamp("2020-09-16")
    assert len(loaded) == 3


def test_exposure_gini_matches_the_hand_example() -> None:
    assert exposure_gini({1: 4}, catalogue_size=4) == pytest.approx(0.75)
    assert exposure_gini({1: 1, 2: 1, 3: 1, 4: 1}, catalogue_size=4) == pytest.approx(0.0)


def test_vbpr_grid_is_a_seed_42_sample_of_32() -> None:
    full = vbpr_full_grid()
    assert len(full) == 32
    chosen = vbpr_param_grid(20)
    assert len(chosen) == 20
    assert chosen == vbpr_param_grid(20)
    assert all(row in full for row in chosen)


def test_personal_scores_keep_history_above_popularity() -> None:
    train = _toy()
    popularity = PopularityRecommender(window_days=2).fit(train)
    assert popularity.score(["u1"], [10, 30, 99])["u1"] == [2.0, 1.0, 0.0]

    repurchase = RepurchaseRecommender(window_days=7).fit(train)
    scores = repurchase.score(["u1", "u_new"], [20, 10, 30])
    assert scores["u1"][0] > scores["u1"][1] > scores["u1"][2]
    same_window = PopularityRecommender(window_days=7).fit(train)
    assert scores["u_new"] == same_window.score(["u_new"], [20, 10, 30])["u_new"]


def test_cascade_breaks_ties_by_article_id() -> None:
    candidates = [
        {"article_id": "0000000002", "visual_score": 0.9, "rank": 1},
        {"article_id": "0000000001", "visual_score": 0.8, "rank": 2},
        {"article_id": "0000000003", "visual_score": 0.1, "rank": 3},
    ]
    result = cascade_rerank(candidates, [0.2, 0.2, 0.9], k=2)
    assert [row["article_id"] for row in result["shown"]] == ["0000000003", "0000000001"]
    assert [row["article_id"] for row in result["visual_side"]] == ["0000000002"]


def test_weighted_rerank_endpoints_match_visual_and_cascade() -> None:
    candidates = [
        {"article_id": "0000000002", "visual_score": 0.9, "rank": 1},
        {"article_id": "0000000001", "visual_score": 0.8, "rank": 2},
        {"article_id": "0000000003", "visual_score": 0.1, "rank": 3},
    ]
    personal = [0.0, 0.5, 2.0]
    visual_only = weighted_rerank(candidates, personal, k=3, alpha=1.0)
    assert [row["article_id"] for row in visual_only["shown"]] == [
        "0000000002",
        "0000000001",
        "0000000003",
    ]
    personal_only = weighted_rerank(candidates, personal, k=3, alpha=0.0)
    cascade = cascade_rerank(candidates, personal, k=3)
    assert [row["article_id"] for row in personal_only["shown"]] == [
        row["article_id"] for row in cascade["shown"]
    ]
    middle = weighted_rerank(candidates, personal, k=1, alpha=0.5)
    assert len(middle["shown"]) == 1
    assert len(middle["visual_side"]) == 2
    with pytest.raises(ValueError):
        weighted_rerank(candidates, personal, alpha=1.5)


def test_weighted_rerank_handles_constant_scores_and_duplicates() -> None:
    candidates = [
        {"article_id": 5, "visual_score": 0.5, "rank": 1},
        {"article_id": 5, "visual_score": 0.4, "rank": 2},
        {"article_id": 3, "visual_score": 0.5, "rank": 3},
    ]
    result = weighted_rerank(candidates, [1.0, 1.0, 1.0], k=5, alpha=0.5)
    assert [row["article_id"] for row in result["shown"]] == ["0000000003", "0000000005"]


def test_vbpr_exclude_removes_earlier_purchases() -> None:
    visual = VisualFeatures(
        article_ids=np.array([10, 20, 30, 40], dtype=np.int64),
        vectors=np.eye(4, dtype=np.float32),
        source={},
    )
    model = VBPRRecommender(factors=4, visual_rank=2, iterations=3, batch_size=2, random_state=0)
    model.set_visual(visual)
    model.fit(_toy())
    default = model.recommend(["u1"], k=4)["u1"]
    filtered = model.recommend(["u1"], k=4, exclude={"u1": {10, 20}})["u1"]
    assert len(default) == 4
    assert not {10, 20} & set(filtered)


def test_vbpr_fits_on_synthetic_vectors() -> None:
    visual = VisualFeatures(
        article_ids=np.array([10, 20, 30], dtype=np.int64),
        vectors=np.eye(3, dtype=np.float32),
        source={},
    )
    model = VBPRRecommender(
        factors=4,
        visual_rank=2,
        iterations=2,
        lr=0.05,
        regularization=0.01,
        random_state=0,
        batch_size=4,
    )
    with pytest.raises(RuntimeError, match="set_visual"):
        VBPRRecommender(iterations=1).fit(_toy())
    model.set_visual(visual)
    model.fit(_toy())
    recs = model.recommend(["u1", "u_new"], k=2)
    assert len(recs["u1"]) == 2
    fallback = PopularityRecommender(window_days=7).fit(_toy()).recommend(["u_new"], k=2)
    assert recs["u_new"] == fallback["u_new"]
    assert len(model.score(["u1"], [10, 99])["u1"]) == 2


def test_vbpr_learns_a_planted_preference() -> None:
    """Users who only ever buy item 10 must end up scoring it above the others.

    Guards against the update being scaled to nothing (all trials ranked at
    random) or exploding.
    """
    rows = []
    for user in range(30):
        for day in range(6):
            rows.append((f"u{user}", 10 if user < 15 else 20, f"2020-09-0{day + 1}"))
    rows.append(("u_anchor", 30, "2020-09-07"))
    train = pd.DataFrame(rows, columns=["customer_id", "article_id", "t_dat"])
    train["t_dat"] = pd.to_datetime(train["t_dat"])

    visual = VisualFeatures(
        article_ids=np.array([10, 20, 30], dtype=np.int64),
        vectors=np.eye(3, dtype=np.float32),
        source={},
    )
    model = VBPRRecommender(
        factors=8,
        visual_rank=4,
        iterations=60,
        lr=0.05,
        regularization=0.001,
        random_state=0,
        batch_size=16,
    )
    model.set_visual(visual)
    model.fit(train)
    scores = model.score(["u0", "u20"], [10, 20, 30])
    assert scores["u0"][0] > scores["u0"][1]
    assert scores["u20"][1] > scores["u20"][0]
    assert all(np.isfinite(value) for row in scores.values() for value in row)


def test_validation_runner_does_not_report_the_test_week(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame(
        {
            "t_dat": ["2020-09-08", "2020-09-09", "2020-09-16"],
            "customer_id": ["u1", "u2", "u3"],
            "article_id": [1, 1, 9],
        }
    ).to_csv(data / "transactions_train.csv", index=False)
    out = tmp_path / "out"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_baselines.py"),
            "--data",
            str(data),
            "--out",
            str(out),
            "--models",
            "popularity",
            "--trial-budget",
            "1",
            "--seeds",
            "42",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "rows test" not in completed.stdout
    payload = json.loads((out / "baseline_results.json").read_text(encoding="utf-8"))
    assert payload["final"] is False
    assert "test" not in payload["models"]["popularity"]
    assert (out / "demo_users.json").exists()
    assert (out / "baseline_cold.tsv").exists()
