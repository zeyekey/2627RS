import json

import numpy as np

from scripts.rq2_significance_v11 import paired, run


def test_paired_difference_by_hand():
    out = paired([np.array([1.0, 0.0, 1.0, 0.0])], [np.array([0.0, 0.0, 0.0, 0.0])], n_boot=50)
    assert out["diff"] == 0.5
    assert np.isclose(out["cohens_dz"], 0.5 / np.sqrt(1 / 3))
    # t = 0.5 / (0.57735 / 2) = 1.7321 with 3 degrees of freedom -> p = 0.1817
    assert np.isclose(out["p_user_ttest"], 0.1817, atol=1e-4)
    assert out["p_seed_ttest"] is None


def test_new_view_only_counts_customers_with_a_new_article(tmp_path):
    (tmp_path / "per_user").mkdir()
    np.savez(tmp_path / "users.npz", cold_user=np.array([True, False, False]), has_new=np.array([True, True, False]))
    for name, new in (("popularity", [0.0, 0.5, 0.0]), ("vbpr_s42", [1.0, 0.5, 0.0])):
        arrays = {f"{v}_{k}": np.array(new, np.float32) for v in ("all", "new") for k in ("ap12", "r20")}
        np.savez(tmp_path / "per_user" / f"{name}.npz", **arrays)
        (tmp_path / "per_user" / f"{name}.json").write_text(json.dumps({v: {"map@12": 0.0} for v in ("all", "new")}))
    result = run(tmp_path, 20)
    diffs = {(t["view"], t["metric"]): (t["diff"], t["n_users"]) for t in result["tests"]}
    assert diffs["new", "MAP@12"] == (0.5, 2)
    assert np.isclose(diffs["all", "MAP@12"][0], 1 / 3) and diffs["all", "MAP@12"][1] == 3
    assert result["summary"]["vbpr"]["new"]["map@12_cold_users"]["mean"] == 1.0
