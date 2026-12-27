"""RQ2 numbers of the v1.1 report, from the saved outputs of ``run_rq2_v11.py`` (nothing is refitted).

    python scripts/rq2_report_v11.py          # writes reports/rq2_v11.json

Adds to ``rq2_significance_v11.py`` what the report needs:
  - MAP@10, MAP@20, Recall@10 and Recall@20, the metrics of Section III-D (MAP@12 only selects settings);
  - VBPR without its popularity fallback: customers without a purchase in the fit window get no list;
  - VBPR without repeated articles: its lists of new articles scored against all purchases;
  - coverage, exposure Gini and novelty from the saved top-20 lists (v1.0 definitions; purchase counts
    of the full train window for both fit windows, so the rows can be compared);
  - the two fit windows against each other.
Tests are those of v1.0: values per customer averaged over seeds 42-46, paired t-test over customers,
1,000 paired bootstrap resamples, Cohen's d_z, Holm correction over every test in the output file.
A window whose runs are not finished is left out; run the script again when they are. The output has
no customer ids.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(_ROOT / "scripts"), str(_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

from rq2_significance_v11 import paired  # noqa: E402
from rq_significance import FIXED, METRICS, SEEDS, holm  # noqa: E402

RUNS = {"84d": "rq2_v11_84d", "full": "rq2_v11"}
WINDOW_START = {"84d": "2020-06-17", "full": None}
VIEWS = ("all", "new")
KS = (10, 20)
MODELS = ("popularity", "repurchase", "als", "bpr", "vbpr", "vbpr_no_visual")
PAIRS = [  # (family, a, b): the difference is a - b
    ("model", "popularity", "repurchase"),
    ("model", "als", "repurchase"),
    ("model", "bpr", "repurchase"),
    ("model", "vbpr", "repurchase"),
    ("model", "vbpr", "als"),
    ("model", "vbpr", "bpr"),
    ("ablation", "popularity", "vbpr"),
    ("ablation", "vbpr_no_visual", "vbpr"),
    ("ablation", "vbpr_no_fallback", "vbpr"),
    ("ablation", "vbpr_no_repeat", "vbpr"),
]


def beyond_accuracy(top: np.ndarray, self_information: np.ndarray, unseen_bits: float, catalogue: int) -> dict:
    """Coverage@K, Gini@K and novelty@K of one top-20 array (rows: customers, -1: empty rank).

    ``self_information`` is indexed by article id for the articles with a train purchase and holds NaN elsewhere.
    """
    out = {}
    for k in KS:
        shown = top[:, :k][top[:, :k] >= 0]
        counts = np.sort(np.unique(shown, return_counts=True)[1])
        ranks = np.arange(catalogue - len(counts) + 1, catalogue + 1, dtype=np.float64)
        total = counts.sum()
        bits = np.full(len(shown), unseen_bits)
        known = shown < len(self_information)
        value = self_information[shown[known]]
        bits[known] = np.where(np.isnan(value), unseen_bits, value)
        out[f"coverage@{k}"] = len(counts) / catalogue
        out[f"gini@{k}"] = float(2 * (ranks * counts).sum() / (catalogue * total) - (catalogue + 1) / catalogue)
        out[f"novelty@{k}"] = float(bits.mean())
    return out


def _spread(values) -> dict:
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def load_window(folder: Path, shared: Path, judge, in_window: np.ndarray, bits: np.ndarray, unseen: float):
    """Per-customer arrays and summary rows of one fit window, or None when a run is missing."""
    names = {m: [m] if m in FIXED else [f"{m}_s{s}" for s in SEEDS] for m in MODELS}
    where = {m: (shared if m in FIXED else folder) / "per_user" for m in MODELS}
    absent = [n for m in MODELS for n in names[m] if not (where[m] / f"{n}_new_top20.npz").exists()]
    if absent:
        print(f"{folder.name}: skipped, not finished ({len(absent)} runs missing, first: {absent[0]})")
        return None
    cold_truth = {u: {i for i in judge.truth[u] if i not in judge.seen_items} for u in judge.users}
    has_cold = np.array([bool(cold_truth[u]) for u in judge.users])
    groups = {"all": np.ones(len(judge.users), bool), "new": judge.has_new}
    arrays, summary = {}, {}

    def rows(runs: list[dict], view: str) -> dict:
        out = {}
        for key, label in METRICS:
            mask = groups[view]
            out[label] = _spread([r[f"{view}_{key}"][mask].mean(dtype=np.float64) for r in runs])
            for name, group in (("warm users", ~judge.cold_user), ("cold users", judge.cold_user)):
                out[f"{label} {name}"] = _spread([r[f"{view}_{key}"][mask & group].mean(dtype=np.float64) for r in runs])
        return out

    for model in MODELS:
        runs = [dict(np.load(where[model] / f"{n}.npz")) for n in names[model]]
        extra: dict[str, dict[str, list]] = {v: {} for v in VIEWS}
        no_repeat = []
        for name in names[model]:
            for view in VIEWS:
                top = np.load(where[model] / f"{name}_{view}_top20.npz")["top"]
                lists = {u: [int(i) for i in row if i >= 0] for u, row in zip(judge.users, top)}
                cold = judge.per_user(lists, cold_truth)
                values = beyond_accuracy(top[groups[view]], bits, unseen, judge.catalogue_size)
                values |= {f"{label} cold items": float(cold[key][has_cold].mean(dtype=np.float64)) for key, label in METRICS}
                for key, value in values.items():
                    extra[view].setdefault(key, []).append(value)
                if model == "vbpr" and view == "new":
                    no_repeat.append({f"all_{k}": v for k, v in judge.per_user(lists, judge.truth).items()})
        records = [json.loads((where[model] / f"{n}.json").read_text(encoding="utf-8")) for n in names[model]]
        arrays[model] = runs
        summary[model] = {"n_seeds": len(runs), "params": records[0].get("params"),
                          **{v: rows(runs, v) | {k: _spread(x) for k, x in extra[v].items()} for v in VIEWS}}
        for key in ("seconds", "visual_to_collaborative_std"):
            if key in records[0]:
                summary[model][key] = _spread([r[key] for r in records])
        if model == "vbpr":
            arrays["vbpr_no_repeat"] = no_repeat
            arrays["vbpr_no_fallback"] = [{k: np.where(in_window, v, 0.0) for k, v in r.items()} for r in runs]
    summary["vbpr_no_repeat"] = {"n_seeds": len(SEEDS), "all": rows(arrays["vbpr_no_repeat"], "all")}
    summary["vbpr_no_fallback"] = {"n_seeds": len(SEEDS), **{v: rows(arrays["vbpr_no_fallback"], v) for v in VIEWS}}
    trials = [t for f in sorted(folder.glob("vbpr_trials*.json"))
              for t in json.loads(f.read_text(encoding="utf-8"))["trials"]]
    values = [t["metrics"]["all"]["map@12"] for t in trials]
    tuning = {"n_trials": len(trials), "min_map@12": min(values), "max_map@12": max(values)} if trials else None
    return arrays, {"models": summary, "vbpr_trials": tuning, "n_users_with_fallback": int((~in_window).sum())}


def compare(windows: dict[str, dict], has_new: np.ndarray, n_boot: int = 1000) -> list[dict]:
    """Every paired test of the report; one Holm family."""
    masks = {"all": np.ones(len(has_new), bool), "new": has_new}
    todo = [(w, w, family, a, b) for w in windows for family, a, b in PAIRS]
    if set(RUNS) <= set(windows):
        todo += [("84d", "full", "window", m, m) for m in ("als", "bpr", "vbpr")]
    tests = []
    for window_a, window_b, family, a, b in todo:
        for view in VIEWS:
            left, right = windows[window_a][a], windows[window_b][b]
            if f"{view}_{METRICS[0][0]}" not in left[0] or f"{view}_{METRICS[0][0]}" not in right[0]:
                continue  # without repeated articles, only the view of all purchases differs
            for key, label in METRICS:
                x, y = ([run[f"{view}_{key}"][masks[view]] for run in runs] for runs in (left, right))
                tests.append({"window": window_a if window_a == window_b else "84d - full", "view": view,
                              "family": family, "a": a, "b": b, "metric": label, **paired(x, y, n_boot)})
    for test, p in zip(tests, holm([t["p_user_ttest"] for t in tests]) if tests else []):
        test["p_holm"] = float(p)
        test["significant_0.05"] = bool(p < 0.05)
    return tests


def main() -> None:
    import cache_validation_frames
    from rq2_eval import Judge

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, default=_ROOT / "outputs", help="folder of rq2_v11 and rq2_v11_84d")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=_ROOT / "reports" / "rq2_v11.json")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    train, validation = cache_validation_frames.load(args.cache or args.outputs / "rq2_v11" / "cache")
    judge = Judge(train, validation)
    counts = train["article_id"].value_counts()
    total = float(counts.sum()) + judge.catalogue_size
    bits = np.full(int(counts.index.max()) + 1, np.nan, dtype=np.float32)
    bits[counts.index.to_numpy()] = -np.log2((counts.to_numpy() + 1) / total)
    arrays, report, bought_in = {}, {}, {}
    for window, start in WINDOW_START.items():
        if start is None:
            bought_in[window] = ~judge.cold_user
        else:
            recent = train.loc[train["t_dat"] >= np.datetime64(start), "customer_id"]
            active = {str(c) for c in recent.cat.categories[np.unique(recent.cat.codes)]}
            bought_in[window] = np.array([u in active for u in judge.users])
            del recent, active
    del train, validation, counts  # the lists and the tests need the memory
    for window, name in RUNS.items():
        found = load_window(args.outputs / name, args.outputs / RUNS["full"], judge, bought_in[window], bits,
                            float(-np.log2(1 / total)))
        if found:
            arrays[window], report[window] = found
    if not report:
        raise SystemExit("no finished window")
    tests = compare(arrays, judge.has_new, args.bootstrap)
    payload = {"n_users": len(judge.users), "n_cold_users": int(judge.cold_user.sum()),
               "n_users_with_new_article": int(judge.has_new.sum()), "bootstrap_resamples": args.bootstrap,
               "holm_family_size": len(tests), "windows": report, "tests": tests}
    args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"written: {args.out} (windows: {', '.join(report)}; {len(tests)} tests)")


if __name__ == "__main__":
    main()
