"""Significance tests and effect sizes for RQ1 and RQ2 (v1.0).

RQ2 (H&M validation week, per-user files from ``run_rq2_ablation.py``):
  - per-user values are averaged over seeds 42-46 first (deterministic models
    have one file);
  - 95% interval of the mean paired difference: 1,000 paired bootstrap
    resamples of users (seed 42);
  - p-value: paired t-test over users; Holm correction over every RQ2 test;
  - effect size: Cohen's d_z of the per-user differences and the relative
    change of the mean;
  - check: paired t-test over the five seed means (stochastic pairs only).
  The cold-user ablation of VBPR sets the AP and recall of the 5,395 cold
  users to zero (no list without the popularity fallback). Removing the
  history personalization from VBPR leaves the tuned popularity ranking.

RQ1 (DeepFashion test split, per-query agreement counts in ``reports/``):
  exact McNemar test on the discordant queries at each K, Holm over every RQ1
  test; effect size = odds ratio of the discordant pairs and Cohen's g.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

METRICS = (("ap10", "MAP@10"), ("ap20", "MAP@20"), ("r10", "Recall@10"), ("r20", "Recall@20"))
SEEDS = (42, 43, 44, 45, 46)
FIXED = {"popularity", "repurchase"}

COMPARISONS = [
    # (family label, a, b): difference is a - b
    ("model", "popularity", "repurchase"),
    ("model", "als", "repurchase"),
    ("model", "bpr", "repurchase"),
    ("model", "vbpr", "repurchase"),
    ("model", "vbpr", "bpr"),
    ("ablation", "popularity", "vbpr"),
    ("ablation", "vbpr_no_visual", "vbpr"),
    ("ablation", "vbpr_no_repeat", "vbpr"),
    ("ablation", "vbpr_no_fallback", "vbpr"),
    ("ablation", "vbpr_84d", "vbpr"),
    ("ablation", "als_84d", "als"),
    ("ablation", "bpr_84d", "bpr"),
]


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def _load_variant(folder: Path, variant: str, cold_mask: np.ndarray) -> dict[str, list[np.ndarray]] | None:
    base = "vbpr" if variant == "vbpr_no_fallback" else variant
    files = [folder / f"{base}.npz"] if base in FIXED else [folder / f"{base}_s{s}.npz" for s in SEEDS]
    files = [f for f in files if f.exists()]
    if not files:
        return None
    out: dict[str, list[np.ndarray]] = {key: [] for key, _ in METRICS}
    for f in files:
        data = np.load(f)
        for key, _ in METRICS:
            arr = data[key].astype(np.float64)
            if variant == "vbpr_no_fallback":
                arr = np.where(cold_mask, 0.0, arr)
            out[key].append(arr)
    return out


def rq2(ablation_dir: Path, n_boot: int) -> dict:
    folder = ablation_dir / "per_user"
    meta = json.loads((ablation_dir / "users.json").read_text(encoding="utf-8"))
    cold_mask = np.asarray(meta["cold_user_mask"], dtype=bool)
    variants = sorted({v for _, a, b in COMPARISONS for v in (a, b)})
    loaded = {v: _load_variant(folder, v, cold_mask) for v in variants}

    def _ms(values: list[float]) -> dict[str, float]:
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }

    extra_keys = ("map@10_cold", "recall@10_cold", "coverage@10", "coverage@20", "gini@10", "gini@20",
                  "novelty@10", "novelty@20", "fit_and_score_seconds")
    summary: dict[str, dict] = {}
    for v, data in loaded.items():
        if data is None:
            continue
        row = {"n_seeds": len(data["ap10"])}
        for key, label in METRICS:
            row[label] = _ms([float(a.mean()) for a in data[key]])
        row["MAP@10 warm users"] = _ms([float(a[~cold_mask].mean()) for a in data["ap10"]])
        row["MAP@10 cold users"] = _ms([float(a[cold_mask].mean()) for a in data["ap10"]])
        base = "vbpr" if v == "vbpr_no_fallback" else v
        names = [f"{base}.json"] if base in FIXED else [f"{base}_s{s}.json" for s in SEEDS]
        jsons = [json.loads((folder / n).read_text(encoding="utf-8")) for n in names if (folder / n).exists()]
        if v != "vbpr_no_fallback":
            for key in extra_keys:
                vals = [float(j[key]) for j in jsons if key in j]
                if vals:
                    row[key] = _ms(vals)
        summary[v] = row

    rng = np.random.default_rng(42)
    n = int(cold_mask.shape[0])
    boot_idx = rng.integers(0, n, size=(n_boot, n), dtype=np.int32)
    tests = []
    for family, a, b in COMPARISONS:
        if loaded.get(a) is None or loaded.get(b) is None:
            continue
        for key, label in METRICS:
            va = np.mean(loaded[a][key], axis=0)
            vb = np.mean(loaded[b][key], axis=0)
            d = va - vb
            mean_d = float(d.mean())
            sd = float(d.std(ddof=1))
            boots = d[boot_idx].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p_user = float(stats.ttest_rel(va, vb).pvalue) if sd > 0 else 1.0
            seed_p = None
            sa, sb = loaded[a][key], loaded[b][key]
            if len(sa) == len(sb) == len(SEEDS):
                ma = np.array([x.mean() for x in sa])
                mb = np.array([x.mean() for x in sb])
                if np.std(ma - mb) > 0:
                    seed_p = float(stats.ttest_rel(ma, mb).pvalue)
            base_mean = float(vb.mean())
            tests.append(
                {
                    "family": family,
                    "a": a,
                    "b": b,
                    "metric": label,
                    "mean_a": float(va.mean()),
                    "mean_b": base_mean,
                    "diff": mean_d,
                    "ci95": [float(lo), float(hi)],
                    "relative_change": mean_d / base_mean if base_mean else None,
                    "cohens_dz": mean_d / sd if sd > 0 else 0.0,
                    "p_user_ttest": p_user,
                    "p_seed_ttest": seed_p,
                    "n_users": n,
                    "n_seeds_a": len(sa),
                    "n_seeds_b": len(sb),
                }
            )
    adjusted = holm([t["p_user_ttest"] for t in tests]) if tests else []
    for t, p in zip(tests, adjusted, strict=True):
        t["p_holm"] = p
        t["significant_0.05"] = bool(p < 0.05)
    return {
        "n_users": n,
        "n_cold_users": int(cold_mask.sum()),
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": 42,
        "holm_family_size": len(tests),
        "summary": summary,
        "list_identity_vbpr_vs_no_visual": list_identity(folder),
        "tests": tests,
    }


def list_identity(folder: Path) -> dict:
    """Share of users whose top-K list is unchanged when VBPR's visual term is removed."""
    out = {}
    for k in (12, 20):
        shares = []
        for seed in SEEDS:
            a, b = folder / f"vbpr_s{seed}_top20.npy", folder / f"vbpr_no_visual_s{seed}_top20.npy"
            if a.exists() and b.exists():
                ta, tb = np.load(a)[:, :k], np.load(b)[:, :k]
                shares.append(float((ta == tb).all(axis=1).mean()))
        if shares:
            out[f"top{k}"] = {"identical_user_share_mean": float(np.mean(shares)), "n_seeds": len(shares),
                              "per_seed": shares}
    return out


def rq1(reports: Path) -> dict:
    tests = []
    for crop, label in (("gt", "gt"), ("det", "det"), ("det_both", "det-both")):
        data = json.loads((reports / f"rq1_analysis_{crop}.json").read_text(encoding="utf-8"))
        n = int(data["n_queries"])
        for k in ("10", "20"):
            agree = data["query_agreement"][k]
            b = int(agree["only_fashionclip"])
            c = int(agree["only_clip"])
            p = float(stats.binomtest(b, b + c, 0.5).pvalue)
            tests.append(
                {
                    "crop": label,
                    "k": int(k),
                    "n_queries": n,
                    "only_fashionclip": b,
                    "only_clip": c,
                    "recall_diff": (b - c) / n,
                    "odds_ratio": b / c if c else None,
                    "cohens_g": b / (b + c) - 0.5,
                    "p_mcnemar_exact": p,
                }
            )
    adjusted = holm([t["p_mcnemar_exact"] for t in tests])
    for t, p in zip(tests, adjusted, strict=True):
        t["p_holm"] = p
    return {"holm_family_size": len(tests), "tests": tests}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ablation", default="outputs/rq2_ablation")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--out", default="outputs/rq2_ablation/significance.json")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    result = {"rq1": rq1(Path(args.reports))}
    if (Path(args.ablation) / "users.json").exists():
        result["rq2"] = rq2(Path(args.ablation), args.bootstrap)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
