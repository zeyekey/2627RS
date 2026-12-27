"""Hand-computed checks for the RQ2 numbers of the v1.1 report (synthetic rows)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import rq2_report_v11 as report  # noqa: E402
from rq2_eval import Judge  # noqa: E402
from src.eval.metrics import exposure_gini  # noqa: E402


def frame(rows):
    out = pd.DataFrame(rows, columns=["customer_id", "article_id"])
    out["customer_id"] = out["customer_id"].astype("category")
    return out


def test_beyond_accuracy_by_hand():
    top = np.full((2, 20), -1)
    top[0, :2], top[1, :2] = [1, 2], [1, 3]
    bits = np.array([np.nan, 1.0, 3.0], dtype=np.float32)  # article 3 has no train purchase
    out = report.beyond_accuracy(top, bits, unseen_bits=7.0, catalogue=4)
    assert out["coverage@10"] == 0.75
    assert out["novelty@10"] == pytest.approx((1 + 3 + 1 + 7) / 4)
    assert out["gini@10"] == pytest.approx(exposure_gini({1: 2, 2: 1, 3: 1}, 4))


@pytest.fixture
def runs(tmp_path):
    """Three customers: a and b bought before, c is new. Every model shows the same lists, VBPR better ones."""
    judge = Judge(frame([("a", 1), ("b", 3)]), frame([("a", 1), ("a", 2), ("b", 3), ("c", 9)]), catalogue_size=10)
    folder = tmp_path / "per_user"
    folder.mkdir()
    for model in report.MODELS:
        good = model == "vbpr"
        lists = {"all": {"a": [1, 2] if good else [5], "b": [3] if good else [5], "c": [9] if good else [5]},
                 "new": {"a": [2] if good else [5], "b": [5], "c": [9] if good else [5]}}
        for name in [model] if model in report.FIXED else [f"{model}_s{s}" for s in report.SEEDS]:
            arrays = {}
            for view, truth in (("all", judge.truth), ("new", judge.new_truth)):
                top = np.full((3, 20), -1)
                for row, user in enumerate(judge.users):
                    top[row, : len(lists[view][user])] = lists[view][user]
                np.savez(folder / f"{name}_{view}_top20.npz", top=top)
                arrays |= {f"{view}_{k}": v for k, v in judge.per_user(lists[view], truth).items()}
            np.savez(folder / f"{name}.npz", **arrays)
            (folder / f"{name}.json").write_text(json.dumps({"params": {}}))
    return tmp_path, judge


def test_ablations_and_views(runs):
    folder, judge = runs
    in_window = np.array([True, True, False])
    arrays, out = report.load_window(folder, folder, judge, in_window, np.full(10, 1.0), 5.0)
    vbpr = out["models"]["vbpr"]
    assert vbpr["all"]["MAP@10"]["mean"] == 1.0
    assert out["models"]["vbpr_no_fallback"]["all"]["MAP@10"]["mean"] == pytest.approx(2 / 3)
    # new lists against all purchases: a finds one of two (AP 1/2), b nothing, c everything
    assert out["models"]["vbpr_no_repeat"]["all"]["MAP@10"]["mean"] == pytest.approx(1.5 / 3)
    assert vbpr["all"]["Recall@10 cold items"]["mean"] == 1.0  # articles 2 and 9 have no train purchase
    tests = report.compare({"84d": arrays, "full": arrays}, judge.has_new, n_boot=20)
    assert len(tests) == 4 * (2 * (9 * 2 + 1) + 3 * 2)
    diff = {(t["window"], t["view"], t["a"], t["b"], t["metric"]): t for t in tests}
    assert diff["84d", "new", "vbpr", "bpr", "MAP@10"]["diff"] == 1.0
    assert diff["84d", "new", "vbpr", "bpr", "MAP@10"]["n_users"] == 2
    assert diff["84d - full", "all", "vbpr", "vbpr", "MAP@10"]["diff"] == 0.0


def test_unfinished_window_is_skipped(runs):
    folder, judge = runs
    (folder / "per_user" / "bpr_s46_new_top20.npz").unlink()
    assert report.load_window(folder, folder, judge, np.ones(3, bool), np.full(10, 1.0), 5.0) is None
