"""Hand-computed checks for the new-articles-only view of RQ2 (synthetic rows)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rq2_eval import Judge, top_new  # noqa: E402
from src.models.matrix_factorization import ALSRecommender  # noqa: E402
from src.models.vbpr import VBPRRecommender  # noqa: E402
from src.models.visual import VisualFeatures  # noqa: E402


def frame(rows):
    out = pd.DataFrame(rows, columns=["customer_id", "article_id"])
    out["customer_id"] = out["customer_id"].astype("category")
    out["t_dat"] = pd.Timestamp("2020-09-01")
    return out


@pytest.fixture
def judge():
    train = frame([("a", 1), ("a", 2), ("b", 3)])
    validation = frame([("a", 1), ("a", 3), ("b", 3), ("c", 9)])
    return Judge(train, validation, catalogue_size=10)


def test_truth_and_history_split(judge):
    assert judge.users == ["a", "b", "c"]
    assert judge.new_truth == {"a": {3}, "b": set(), "c": {9}}
    assert judge.has_new.tolist() == [True, False, True]
    assert judge.cold_user.tolist() == [False, False, True]


def test_scores_match_hand_computation(judge):
    lists = {"a": [2, 1, 3], "b": [3], "c": [1, 2]}
    every = np.ones(3, bool)
    arrays = judge.per_user(lists, judge.truth)
    # a: hits at ranks 2 and 3, two relevant -> (1/2 + 2/3) / 2; b: 1; c: 0
    assert arrays["ap12"] == pytest.approx([(1 / 2 + 2 / 3) / 2, 1.0, 0.0])
    assert arrays["r12"] == pytest.approx([1.0, 1.0, 0.0])
    fresh = {u: top_new(lists[u], judge.history.get(u, set())) for u in judge.users}
    assert fresh["a"] == [3]
    new = judge.per_user(fresh, judge.new_truth)
    summary = judge.summary(fresh, new, judge.has_new, judge.new_truth)
    assert summary["map@12"] == pytest.approx(0.5)  # a scores 1, c scores 0, b has nothing new
    assert summary["n_users"] == 2
    assert summary["map@12_cold_item"] == 0.0  # only c bought an article without purchases


def test_als_can_leave_out_earlier_purchases():
    train = frame([(f"u{u}", i) for u in range(12) for i in range(8) if (u + i) % 3])
    model = ALSRecommender(factors=4, iterations=3, num_threads=1).fit(train)
    bought = set(train.loc[train["customer_id"] == "u1", "article_id"])
    kept = model.recommend(["u1"], 3)["u1"]
    fresh = model.recommend(["u1"], 3, exclude_history=True)["u1"]
    assert len(kept) == 3
    assert not bought & set(fresh[: 8 - len(bought)])


def test_unknown_projection_update_is_rejected():
    with pytest.raises(ValueError):
        VBPRRecommender(projection_update="sum")


def test_repaired_projection_keeps_the_visual_term_alive():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(40, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    rows = [(f"u{u}", int(i)) for u in range(200) for i in rng.choice(40, 5, p=np.r_[[0.04] * 20, [0.01] * 20])]
    norms = {}
    for update in ("mean", "adam"):
        model = VBPRRecommender(factors=8, visual_rank=8, lr=0.05, iterations=60, batch_size=512,
                                projection_update=update)
        model.set_visual(VisualFeatures(article_ids=np.arange(40), vectors=vectors, source={}))
        model.fit(frame(rows))
        norms[update] = float(np.linalg.norm(model._projection))
    assert norms["adam"] > 3 * norms["mean"]
