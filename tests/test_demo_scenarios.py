"""Synthetic checks for the template-based demo scenarios (no H&M data needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.demo_scenarios import (
    COLD_ID,
    build_table,
    load_templates,
    main,
    profile_line,
    select_users,
    write_table,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_END = "2020-09-08"

ARTICLES = pd.DataFrame(
    {
        "article_id": [1, 2, 3, 4, 5, 6],
        "product_type_name": ["Trousers", "Trousers", "Dress", "Dress", "T-shirt", "Sweater"],
        "product_group_name": ["Garment Lower body"] * 2 + ["Garment Full body"] * 2 + ["Garment Upper body"] * 2,
        "colour_group_name": ["Black", "Blue", "Red", "Black", "White", "Grey"],
    }
).set_index("article_id")

TEMPLATES = [
    {"role": "new_shopper", "rule": "cold", "label": "New shopper (no history)", "short": "New shopper"},
    {"role": "trousers_buyer", "rule": "dominant", "column": "product_type_name", "value": "Trousers",
     "min_share": 0.5, "min_purchases": 10, "label": "Mostly trousers"},
    {"role": "dress_buyer", "rule": "dominant", "column": "product_type_name", "value": "Dress",
     "min_share": 0.5, "min_purchases": 10, "label": "Mostly dresses"},
    {"role": "repeat_buyer", "rule": "repeat", "min_repeat_share": 0.3, "min_purchases": 10,
     "label": "Repeat buyer"},
]


def _rows(customer, articles, day="2020-08-01"):
    return [{"t_dat": day, "customer_id": customer, "article_id": a} for a in articles]


@pytest.fixture
def frame():
    rows = []
    rows += _rows("cust_a", [1] * 4 + [2] * 4 + [5, 6, 5, 6])          # 8/12 trousers
    rows += _rows("cust_b", [1, 2] * 5)                                 # 10/10 trousers
    rows += _rows("cust_c", [3, 4, 3, 4, 3, 4, 5, 6, 5, 6])             # 6/10 dresses
    rows += _rows("cust_d", [5] * 10 + [6] * 2)                         # (12-2)/12 repeats, beats cust_b's 0.8
    rows += _rows("cust_e", [3, 4] * 10, day="2020-09-10")              # validation week only
    rows += _rows("cust_c", [3] * 30, day="2020-09-16")                 # test week: must be ignored
    out = pd.DataFrame(rows)
    out["t_dat"] = pd.to_datetime(out["t_dat"])
    return out


def test_select_uses_fit_window_only(frame):
    users, profiles, unmatched = select_users(frame, ARTICLES, TEMPLATES, train_end=TRAIN_END)
    assert users == {
        "new_shopper": COLD_ID,
        "trousers_buyer": "cust_a",   # n 12 and 10 tie on distance to the median; shares tie too; id
        "dress_buyer": "cust_c",      # cust_e only bought after train_end
        "repeat_buyer": "cust_a",     # share 0.67 is nearest the pool's median share (0.73)
    }
    assert unmatched == []
    assert profiles["dress_buyer"]["n_purchases"] == 10   # the 30 test-week rows are not counted
    assert profiles["repeat_buyer"]["repeat_share"] == pytest.approx(0.667)
    assert profiles["new_shopper"]["n_purchases"] == 0


def test_profiles_hold_no_customer_id(frame):
    _users, profiles, _ = select_users(frame, ARTICLES, TEMPLATES, train_end=TRAIN_END)
    text = json.dumps(profiles)
    assert "cust_" not in text
    assert profiles["trousers_buyer"]["top_product_types"][0] == {"value": "Trousers", "share": 0.667}
    assert profiles["trousers_buyer"]["days_since_last_purchase"] == 38


def test_a_typical_match_is_chosen_not_the_most_extreme():
    rows = pd.DataFrame(_rows("bulk", [1] * 100) + _rows("mid_a", [1] * 8 + [3] * 4)
                        + _rows("mid_b", [2] * 9 + [5] * 3) + _rows("low", [1] * 10))
    users, profiles, _ = select_users(rows, ARTICLES, TEMPLATES[1:2], train_end=TRAIN_END)
    # trouser buyers: n = 100, 12, 12, 10 -> median 12; shares 1, .67, .75, 1 -> median .875: mid_b
    assert users["trousers_buyer"] == "mid_b" and profiles["trousers_buyer"]["n_purchases"] == 12


def test_ties_break_toward_the_smallest_id():
    rows = pd.DataFrame(_rows("z_late", [1] * 10) + _rows("a_early", [2] * 10))
    users, _, _ = select_users(rows, ARTICLES, TEMPLATES[1:2], train_end=TRAIN_END)
    assert users["trousers_buyer"] == "a_early"


def test_unmatched_templates_are_reported(frame):
    templates = [{"role": "skirt_buyer", "rule": "dominant", "column": "product_type_name", "value": "Skirt",
                  "min_share": 0.5, "min_purchases": 10}]
    users, profiles, unmatched = select_users(frame, ARTICLES, templates, train_end=TRAIN_END)
    assert users == {} and profiles == {} and unmatched == ["skirt_buyer"]


def test_template_file_is_checked(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"templates": [{"role": "x", "rule": "dominant", "column": "price"}]}))
    with pytest.raises(ValueError):
        load_templates(path)
    path.write_text(json.dumps({"templates": [{"role": "x", "rule": "cold"}, {"role": "x", "rule": "cold"}]}))
    with pytest.raises(ValueError):
        load_templates(path)
    assert [t["role"] for t in load_templates(ROOT / "configs" / "demo_scenarios.json")][0] == "new_shopper"


def _cascade(users):
    return {
        "schema": "personal_cascade/v1",
        "model": "repurchase",
        "mode": "cascade",
        "users": {role: {"user_id": uid, "has_fit_history": uid != COLD_ID,
                         "shown": [{"rank": i + 1, "article_id": f"{a:010d}"} for i, a in enumerate(items)]}
                  for role, (uid, items) in users.items()},
    }


def test_table_has_labels_markers_and_no_ids(frame, tmp_path):
    users, profiles, _ = select_users(frame, ARTICLES, TEMPLATES, train_end=TRAIN_END)
    candidates = {"candidates": [{"rank": r, "article_id": a} for r, a in
                                 enumerate([5, 5, 3, 1, 2, 4, 6], start=1)]}
    cascade = _cascade({"new_shopper": (users["new_shopper"], [2, 4, 6]),
                        "trousers_buyer": (users["trousers_buyer"], [1, 2, 5])})
    table = build_table(candidates, cascade, profiles, ARTICLES, k=3)
    # report rule: the new shopper gets the visual order, so it shares the first column
    assert table["headers"] == ["Rank", "Visual only = New shopper", "Mostly trousers"]
    assert table["rows"][0]["cells"] == ["T-shirt, White", "Trousers, Black *"]
    assert table["rows"][1]["cells"][0] == "Dress, Red"          # the duplicate article 5 is dropped
    assert table["missing_roles"] == ["dress_buyer", "repeat_buyer"]
    assert table["profiles"][0] == "New shopper (no history): no purchase in the fit window."
    model_rule = build_table(candidates, cascade, profiles, ARTICLES, k=3, cold_rule="model")
    assert model_rule["headers"] == ["Rank", "Visual only", "New shopper", "Mostly trousers"]
    assert model_rule["rows"][0]["cells"][1] == "Trousers, Blue"   # hybrid_demo's own order
    paths = write_table(table, tmp_path / "table")
    text = "".join(path.read_text(encoding="utf-8") for path in paths)
    assert "not an evaluated result" in paths[0].read_text(encoding="utf-8")
    assert "cust_" not in text and COLD_ID not in text and "0000000001" not in text


def test_table_rejects_other_files(frame):
    with pytest.raises(ValueError):
        build_table({"candidates": []}, {"schema": "photo_to_candidates/v1"}, {}, ARTICLES)


def test_profile_line_reads_well(frame):
    _users, profiles, _ = select_users(frame, ARTICLES, TEMPLATES, train_end=TRAIN_END)
    assert profile_line(profiles["new_shopper"]) == "New shopper (no history): no purchase in the fit window."
    assert profile_line(profiles["dress_buyer"]).startswith("Mostly dresses: 10 purchases (4 distinct articles)")
    from scripts.demo_scenarios import profile_brief
    assert profile_brief(profiles["dress_buyer"]) == "Mostly dresses: 10 purchases, 60% dress"
    assert profile_brief(profiles["repeat_buyer"]) == "Repeat buyer: 12 purchases, 67% repeats"
    assert profile_brief(profiles["new_shopper"]) == "New shopper: no purchase"


def test_select_cli_end_to_end(frame, tmp_path, monkeypatch):
    data = tmp_path / "hm"
    data.mkdir()
    ARTICLES.reset_index().to_csv(data / "articles.csv", index=False)
    frame.assign(t_dat=frame["t_dat"].dt.strftime("%Y-%m-%d")).to_csv(data / "transactions_train.csv", index=False)
    monkeypatch.chdir(ROOT)
    out = tmp_path / "scenarios"
    main(["select", "--data", str(data), "--out-dir", str(out), "--chunksize", "7"])
    users = json.loads((out / "scenario_users.json").read_text(encoding="utf-8"))
    profiles = json.loads((out / "scenario_profiles.json").read_text(encoding="utf-8"))
    assert users["dress_buyer"] == "cust_c" and users["trousers_buyer"] == "cust_a"
    assert profiles["profiles"]["dress_buyer"]["n_purchases"] == 10
    assert "cust_" not in json.dumps(profiles)
