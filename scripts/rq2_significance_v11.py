"""Paired tests for the v1.1 RQ2 runs, on all purchases and on articles new to the customer.

Input: ``per_user/*.npz`` and ``users.npz`` from ``run_rq2_v11.py``. The method is that of v1.0
(``rq_significance.py``): per-user values averaged over seeds 42-46, paired t-test over users,
Holm correction over every test in this file, 1,000 paired bootstrap resamples of users
(seed 42), Cohen's d_z, and a paired t-test over the five seed means as a check.
The new-articles view only counts customers who bought an article that was new to them.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy import stats

try:
    from scripts.rq_significance import FIXED, SEEDS, holm
except ModuleNotFoundError:  # run as a script
    from rq_significance import FIXED, SEEDS, holm

METRICS = (("ap12", "MAP@12"), ("r20", "Recall@20"))
VIEWS = ("all", "new")
MODELS = ("popularity", "repurchase", "als", "bpr", "vbpr", "vbpr_no_visual")
COMPARISONS = [
    ("model", "vbpr", "popularity"),
    ("model", "vbpr", "repurchase"),
    ("model", "vbpr", "als"),
    ("model", "vbpr", "bpr"),
    ("model", "als", "popularity"),
    ("model", "als", "repurchase"),
    ("ablation", "vbpr", "vbpr_no_visual"),
]


def paired(a: list[np.ndarray], b: list[np.ndarray], n_boot: int = 1000) -> dict:
    """Difference a - b of per-user values; each argument has one array per seed."""
    va, vb = np.mean(a, axis=0, dtype=np.float64), np.mean(b, axis=0, dtype=np.float64)
    d = va - vb
    rng = np.random.default_rng(42)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    sd = float(d.std(ddof=1))
    seed_p = None
    if len(a) == len(b) == len(SEEDS):
        by_seed = np.array([x.mean(dtype=np.float64) - y.mean(dtype=np.float64) for x, y in zip(a, b)])
        if by_seed.std() > 0:
            seed_p = float(stats.ttest_1samp(by_seed, 0.0).pvalue)
    return {
        "mean_a": float(va.mean()), "mean_b": float(vb.mean()), "diff": float(d.mean()),
        "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
        "relative_change": float(d.mean() / vb.mean()) if vb.mean() else None,
        "cohens_dz": float(d.mean() / sd) if sd > 0 else 0.0,
        "p_user_ttest": float(stats.ttest_1samp(d, 0.0).pvalue) if sd > 0 else 1.0,
        "p_seed_ttest": seed_p, "n_users": len(d), "n_seeds_a": len(a), "n_seeds_b": len(b),
    }


def run(folder: Path, n_boot: int) -> dict:
    users = np.load(folder / "users.npz")
    cold = users["cold_user"]
    masks = {"all": np.ones(len(cold), bool), "new": users["has_new"]}
    summary, loaded = {}, {}
    for model in MODELS:
        names = [model] if model in FIXED else [f"{model}_s{s}" for s in SEEDS]
        names = [n for n in names if (folder / "per_user" / f"{n}.npz").exists()]
        if not names:
            continue
        loaded[model] = [dict(np.load(folder / "per_user" / f"{n}.npz")) for n in names]
        records = [json.loads((folder / "per_user" / f"{n}.json").read_text(encoding="utf-8")) for n in names]

        def spread(values):
            return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}

        summary[model] = {"n_seeds": len(names)}
        for view in VIEWS:
            row = {k: spread([r[view][k] for r in records]) for k in records[0][view]}
            for group, mask in (("cold_users", cold & masks[view]), ("warm_users", ~cold & masks[view])):
                row[f"map@12_{group}"] = spread([x[f"{view}_ap12"][mask].mean() for x in loaded[model]])
            summary[model][view] = row
        if "visual_to_collaborative_std" in records[0]:
            summary[model]["visual_to_collaborative_std"] = spread([r["visual_to_collaborative_std"] for r in records])
    tests = []
    for view in VIEWS:
        for family, a, b in COMPARISONS:
            if a in loaded and b in loaded:
                for key, label in METRICS:
                    x, y = ([run_[f"{view}_{key}"][masks[view]] for run_ in loaded[m]] for m in (a, b))
                    tests.append({"view": view, "family": family, "a": a, "b": b, "metric": label,
                                  **paired(x, y, n_boot)})
    for test, p in zip(tests, holm([t["p_user_ttest"] for t in tests]) if tests else []):
        test["p_holm"] = float(p)
        test["significant_0.05"] = bool(p < 0.05)
    return {"n_users": len(cold), "n_cold_users": int(cold.sum()), "n_users_with_new_article": int(masks["new"].sum()),
            "bootstrap_resamples": n_boot, "holm_family_size": len(tests), "summary": summary, "tests": tests}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("outputs/rq2_v11"))
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    for name in FIXED:  # fitted once, with the full-window run: their own windows are shorter than 84 days
        for ending in (".npz", ".json"):
            source, target = args.runs.with_name("rq2_v11") / "per_user" / (name + ending), args.runs / "per_user" / (name + ending)
            if source.exists() and not target.exists():
                shutil.copy2(source, target)
    result = run(args.runs, args.bootstrap)
    (args.runs / "significance.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for t in result["tests"]:
        print(f"{t['view']:3} {t['a']:>9} - {t['b']:<14} {t['metric']:<9} {t['diff']:+.5f} "
              f"[{t['ci95'][0]:+.5f}, {t['ci95'][1]:+.5f}] p_holm={t['p_holm']:.2g} dz={t['cohens_dz']:+.3f}")


if __name__ == "__main__":
    main()
