"""RQ2 ablation and per-user scores for the significance tests (validation week only).

Every variant uses the tuned settings in ``baseline_results.json``; nothing is
re-tuned. Each run writes per-user AP@K and Recall@K (one array per metric,
aligned with ``users.json``) so paired tests can be run afterwards. Runs that
already have a file are skipped, so the script can be restarted.

Variants (seeds 42-46 for the stochastic models; popularity and repurchase once):
  popularity, repurchase, als, bpr, vbpr           selected models, full train window
  vbpr_no_visual                                   VBPR refit with the visual term removed
  vbpr_no_repeat                                   same VBPR fit, earlier purchases removed
  als_84d, bpr_84d, vbpr_84d                       fit on the last 84 days of train only

The reserved test week is never read (``load_validation_frames(final=False)``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

_ROOT = Path(__file__).resolve().parents[1]
for _deps in (_ROOT / ".pydeps", _ROOT / ".pydeps-cu"):
    if _deps.is_dir():
        sys.path.insert(0, str(_deps))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data.split import load_split_config  # noqa: E402
from src.data.transactions import load_validation_frames  # noqa: E402
from src.eval.metrics import average_precision_at_k, recall_at_k  # noqa: E402
from src.eval.ranking import cold_item_ids, item_purchase_counts, slice_metrics, truth_by_user  # noqa: E402
from src.models import MODEL_REGISTRY  # noqa: E402
from src.models.visual import VisualFeatures, load_visual_features  # noqa: E402

KS = (10, 12, 20)
SEED_VARIANTS = ("vbpr", "vbpr_no_repeat", "vbpr_no_visual", "vbpr_84d", "als", "bpr", "als_84d", "bpr_84d")
FIXED_VARIANTS = ("popularity", "repurchase")
WINDOW_START = "2020-06-17"  # last 84 days of train (2020-06-17..09-08), as in the v0.3 runs


def _per_user(recs: dict, truth: dict, users: list) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k in KS:
        out[f"ap{k}"] = np.array(
            [average_precision_at_k(recs.get(u, []), truth[u], k) for u in users], dtype=np.float32
        )
        out[f"r{k}"] = np.array([recall_at_k(recs.get(u, []), truth[u], k) for u in users], dtype=np.float32)
    return out


def _model(name: str, params: dict, seed: int, threads: int):
    kwargs = dict(params)
    if name in {"als", "bpr", "vbpr"}:
        kwargs["random_state"] = seed
    if name in {"als", "bpr"}:
        kwargs["num_threads"] = threads
    return MODEL_REGISTRY[name](**kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--vectors", default="data/hm_vectors/hm_vectors")
    ap.add_argument("--params-from", default="outputs/rq2_validation/baseline_results.json")
    ap.add_argument("--out", default="outputs/rq2_ablation")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--variants", default=",".join(FIXED_VARIANTS + SEED_VARIANTS))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("RQ2_THREADS", "8")))
    args = ap.parse_args()

    out = Path(args.out)
    (out / "per_user").mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    wanted = [v.strip() for v in args.variants.split(",") if v.strip()]
    params = {
        name: dict(rec["best_params"])
        for name, rec in json.loads(Path(args.params_from).read_text(encoding="utf-8"))["models"].items()
    }

    cfg = load_config(args.config)
    split_cfg = load_split_config(cfg["paths"]["split_config_file"])
    catalogue_size = int(cfg.get("catalogue_size", 105542))
    print("Loading transactions (test week dropped while reading)…", flush=True)
    train, validation, _test = load_validation_frames(Path(args.data) / "transactions_train.csv", split_cfg)
    window = train.loc[train["t_dat"] >= pd.Timestamp(WINDOW_START)].copy()
    window["customer_id"] = window["customer_id"].cat.remove_unused_categories()
    print(
        f"train={len(train):,} validation={len(validation):,} "
        f"84-day window from {WINDOW_START}: {len(window):,} rows, "
        f"{window['customer_id'].nunique():,} users",
        flush=True,
    )

    truth = truth_by_user(validation)
    users = sorted((u for u, items in truth.items() if items), key=str)
    train_users = set(train["customer_id"].unique())
    cold_users = {u for u in users if u not in train_users}
    counts = item_purchase_counts(train)
    cold_items = cold_item_ids(counts, int(split_cfg.get("cold_item_max_train_purchases", 0)),
                               also_check=set().union(*truth.values()))
    (out / "users.json").write_text(
        json.dumps(
            {
                "n_users": len(users),
                "cold_user_mask": [u in cold_users for u in users],
                "window_start": WINDOW_START,
                "window_rows": int(len(window)),
                "window_users": int(window["customer_id"].nunique()),
                "train_rows": int(len(train)),
                "validation_rows": int(len(validation)),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Novelty (eq. 7 of the report): self-information under smoothed train counts.
    total = float(counts.sum()) + catalogue_size
    self_info = {int(item): float(-np.log2((int(c) + 1) / total)) for item, c in counts.items()}
    unseen_bits = float(-np.log2(1.0 / total))

    history: dict | None = None
    visual = load_visual_features(args.vectors)
    no_visual = VisualFeatures(
        article_ids=visual.article_ids,
        vectors=np.zeros_like(visual.vectors),
        source={"note": "visual term removed (all vectors zero)"},
    )

    def save(variant: str, seed: int | None, recs: dict, seconds: float) -> None:
        tag = variant if seed is None else f"{variant}_s{seed}"
        arrays = _per_user(recs, truth, users)
        np.savez_compressed(out / "per_user" / f"{tag}.npz", **arrays)
        metrics = slice_metrics(
            recs,
            truth,
            cold_items=cold_items,
            cold_users=cold_users,
            ks=list(KS),
            beyond_ks=[10, 20],
            catalogue_size=catalogue_size,
        )
        for k in (10, 20):
            bits = [
                self_info.get(int(item), unseen_bits)
                for u in users
                for item in recs.get(u, [])[:k]
            ]
            metrics[f"novelty@{k}"] = float(np.mean(bits)) if bits else 0.0
        top = np.full((len(users), max(KS)), -1, dtype=np.int64)
        for row, u in enumerate(users):
            items = [int(x) for x in recs.get(u, [])[: max(KS)]]
            top[row, : len(items)] = items
        np.save(out / "per_user" / f"{tag}_top20.npy", top)
        metrics["fit_and_score_seconds"] = seconds
        (out / "per_user" / f"{tag}.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
        print(f"  {tag}: MAP@12={metrics['map@12']:.5f} MAP@10={metrics['map@10']:.5f} ({seconds:.0f}s)", flush=True)

    def done(variant: str, seed: int | None) -> bool:
        tag = variant if seed is None else f"{variant}_s{seed}"
        return (out / "per_user" / f"{tag}.npz").exists()

    for variant in FIXED_VARIANTS:
        if variant in wanted and not done(variant, None):
            started = time.perf_counter()
            model = _model(variant, params[variant], 42, args.threads).fit(train)
            save(variant, None, model.recommend(users, k=max(KS)), time.perf_counter() - started)

    for seed in seeds:
        print(f"\n== seed {seed} ==", flush=True)
        if ("vbpr" in wanted and not done("vbpr", seed)) or (
            "vbpr_no_repeat" in wanted and not done("vbpr_no_repeat", seed)
        ):
            started = time.perf_counter()
            model = _model("vbpr", params["vbpr"], seed, args.threads)
            model.set_visual(visual)
            model.fit(train)
            recs = model.recommend(users, k=max(KS), keep_gpu=True)
            save("vbpr", seed, recs, time.perf_counter() - started)
            if history is None:
                history = (
                    train.groupby("customer_id", observed=True)["article_id"]
                    .agg(lambda s: set(int(x) for x in s))
                    .to_dict()
                )
            mine = {u: history[u] for u in users if u in history}
            started = time.perf_counter()
            recs = model.recommend(users, k=max(KS), exclude=mine)
            save("vbpr_no_repeat", seed, recs, time.perf_counter() - started)
            del model
        if "vbpr_no_visual" in wanted and not done("vbpr_no_visual", seed):
            started = time.perf_counter()
            model = _model("vbpr", params["vbpr"], seed, args.threads)
            model.set_visual(no_visual)
            model.fit(train)
            save("vbpr_no_visual", seed, model.recommend(users, k=max(KS)), time.perf_counter() - started)
            del model
        if "vbpr_84d" in wanted and not done("vbpr_84d", seed):
            started = time.perf_counter()
            model = _model("vbpr", params["vbpr"], seed, args.threads)
            model.set_visual(visual)
            model.fit(window)
            save("vbpr_84d", seed, model.recommend(users, k=max(KS)), time.perf_counter() - started)
            del model
        for name, frame, variant in (
            ("als", train, "als"),
            ("bpr", train, "bpr"),
            ("als", window, "als_84d"),
            ("bpr", window, "bpr_84d"),
        ):
            if variant in wanted and not done(variant, seed):
                started = time.perf_counter()
                model = _model(name, params[name], seed, args.threads).fit(frame)
                save(variant, seed, model.recommend(users, k=max(KS)), time.perf_counter() - started)
                del model
    print("ABLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
