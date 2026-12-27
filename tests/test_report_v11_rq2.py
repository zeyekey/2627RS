"""The discussion of RQ2 states directions in words; they must agree with the committed result file."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import report_v11_rq2 as V  # noqa: E402


@pytest.fixture(scope="module")
def q():
    return V.Rq2(ROOT / "reports" / "rq2_v11.json")


def test_stated_directions(q):
    def up(window, a, b, view="all", metric="MAP@10"):
        t = q.t(window, a, b, view, metric)
        return V.sig(t) and t["diff"] > 0

    def down(window, a, b, view="all", metric="MAP@10"):
        t = q.t(window, a, b, view, metric)
        return V.sig(t) and t["diff"] < 0

    assert all(up("84d - full", m, m, view) for m in V.LEARNED for view in ("all", "new"))
    assert all(down(w, m, "repurchase") for w in V.WINDOWS for m in V.LEARNED)
    assert all(down(w, "vbpr", "als", view) for w in V.WINDOWS for view in ("all", "new"))
    # image term: gain on the full window, loss on 84 days over all purchases, no clear change there on new articles
    assert down("full", "vbpr_no_visual", "vbpr") and down("full", "vbpr_no_visual", "vbpr", "new")
    assert up("84d", "vbpr_no_visual", "vbpr") and not V.sig(q.t("84d", "vbpr_no_visual", "vbpr", "new"))
    # Popularity against VBPR
    assert not V.sig(q.t("84d", "popularity", "vbpr", "new"))
    assert up("full", "popularity", "vbpr") and up("full", "popularity", "vbpr", "new")
    assert q.m("full", "vbpr") < q.m("84d", "vbpr_no_visual")


def test_best_models(q):
    assert {V.best(q, w, "all") for w in V.WINDOWS} == {"repurchase"}
    everything = {(w, m): q.m(w, m, view="new") for w in V.WINDOWS for m in V.MODELS}
    assert max(everything, key=everything.get) == ("84d", "als")
