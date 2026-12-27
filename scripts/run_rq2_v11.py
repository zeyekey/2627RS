"""RQ2 runs of v1.1 (validation week only; the reserved test week is never read).

1. ``--stage tune``: 20 VBPR configurations with the repaired projection update, seed 42, full
   train window, selected by validation MAP@12 as for the other models. The number of epochs is
   one of the tuned settings: one fit is scored at each epoch in ``checkpoints``, and each scored
   point counts as one trial of the budget.
2. ``--stage vbpr``: the selected VBPR and the same model without its visual term, seeds 42-46.
3. ``--stage baselines``: popularity, repurchase, ALS and BPR at their v1.0 settings
   (``outputs/rq2_validation/baseline_results.json``), ALS and BPR with seeds 42-46.

``--window 84d`` repeats the comparison with VBPR, ALS and BPR fitted on the last 84 days of train.
VBPR gets its own 20 trials there (grid entry ``84d``); ALS and BPR use ``BEST_84D``, the best
settings known for this window from the 20-trial searches of v0.3 and v1.0. Popularity and repurchase do not change: their
windows are 14 and 3 days, and repurchase keeps the whole purchase history.

Every final run is scored twice: on all validation purchases (the v1.0 protocol), and only on
articles that are new to the customer (earlier purchases removed from the list and from the
relevant set). Per-user AP and recall go to ``per_user/`` for the paired tests. Finished runs are
skipped, so an interrupted command can be started again.
"""

from __future__ import annotations

import argparse
import gc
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
for _path in (str(_ROOT / "scripts"), str(_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

import cache_validation_frames  # noqa: E402
from rq2_eval import Judge, top_new, vbpr_lists, visual_share  # noqa: E402
from src.models import MODEL_REGISTRY  # noqa: E402
from src.models.visual import VisualFeatures, load_visual_features  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
WINDOW_START = "2020-06-17"
# ALS: selected in v0.3 by 20 trials on the 84-day window (validation MAP@12, seed 42).
# BPR: v0.3 selected 100 iterations, the end of its grid; the 150 of v1.0 score higher on this window.
BEST_84D = {"als": {"factors": 128, "regularization": 1.0, "iterations": 10, "alpha": 40.0},
            "bpr": {"factors": 128, "regularization": 0.001, "iterations": 150, "alpha": 1.0}}
GRID = _ROOT / "configs" / "vbpr_v11_grid.json"


def write_json(path: Path, payload) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    part.replace(path)


def score(judge: Judge, everything: dict, fresh: dict) -> tuple[dict, dict]:
    every = np.ones(len(judge.users), bool)
    arrays = {"all": judge.per_user(everything, judge.truth), "new": judge.per_user(fresh, judge.new_truth)}
    metrics = {
        "all": judge.summary(everything, arrays["all"], every, judge.truth),
        "new": judge.summary(fresh, arrays["new"], judge.has_new, judge.new_truth),
    }
    return metrics, arrays


def save(out: Path, tag: str, metrics: dict, arrays: dict, lists: dict[str, dict], users: list) -> None:
    for view, recs in lists.items():
        top = np.full((len(users), 20), -1, dtype=np.int32)
        for row, user in enumerate(users):
            top[row, : len(recs[user])] = [int(i) for i in recs[user][:20]]
        np.savez_compressed(out / "per_user" / f"{tag}_{view}_top20.npz", top=top)
    np.savez_compressed(out / "per_user" / f"{tag}.npz",
                        **{f"{view}_{key}": value for view, part in arrays.items() for key, value in part.items()})
    write_json(out / "per_user" / f"{tag}.json", metrics)
    print(f"{time.strftime('%H:%M')} {tag}: all MAP@12={metrics['all']['map@12']:.5f} "
          f"new MAP@12={metrics['new']['map@12']:.5f}", flush=True)


def fit_vbpr(params: dict, seed: int, train, visual, checkpoints, callback):
    model = MODEL_REGISTRY["vbpr"](**params, random_state=seed)
    model.set_visual(visual)
    model.checkpoints = frozenset(checkpoints)
    model.on_checkpoint = lambda epoch: callback(model, epoch)
    model.fit(train)
    model._release_gpu()
    gc.collect()


def best_params(out: Path) -> dict:
    """Winner over every trial file (the grid can be split over several GPUs)."""
    trials = [t for f in sorted(out.glob("vbpr_trials*.json"))
              for t in json.loads(f.read_text(encoding="utf-8"))["trials"]]
    return max(trials, key=lambda t: t["metrics"]["all"]["map@12"])["params"]


def tune(out: Path, judge: Judge, train, visual, part: str, window: str) -> None:
    grid = json.loads(GRID.read_text(encoding="utf-8"))["windows"][window]
    index, count = (int(x) for x in part.split("/"))
    grid["configs"] = grid["configs"][index::count]
    path = out / ("vbpr_trials.json" if count == 1 else f"vbpr_trials_{index}.json")
    trials = json.loads(path.read_text(encoding="utf-8"))["trials"] if path.exists() else []
    for config in grid["configs"]:
        params = {**grid["fixed"], **config, "iterations": max(grid["checkpoints"])}
        have = {t["params"]["iterations"] for t in trials
                if {k: v for k, v in t["params"].items() if k != "iterations"}
                == {k: v for k, v in params.items() if k != "iterations"}}
        if have >= set(grid["checkpoints"]):
            continue
        started = time.perf_counter()

        def record(model, epoch, params=params, have=have, started=started):
            if epoch in have:
                return
            metrics, _ = score(judge, *vbpr_lists(model, judge.users, judge.history))
            trials.append({"params": {**params, "iterations": epoch}, "metrics": metrics,
                           "visual_to_collaborative_std": visual_share(model),
                           "seconds": time.perf_counter() - started})
            best = max(trials, key=lambda t: t["metrics"]["all"]["map@12"])
            write_json(path, {"seed": 42, "selection_metric": "map@12 on all validation purchases",
                              "best_params": best["params"], "best_map@12": best["metrics"]["all"]["map@12"],
                              "trials": trials})
            print(f"{time.strftime('%H:%M')} trial {len(trials)}: {config} epochs={epoch} "
                  f"all={metrics['all']['map@12']:.5f} new={metrics['new']['map@12']:.5f} "
                  f"cold={metrics['new']['map@12_cold_item']:.5f}", flush=True)

        fit_vbpr(params, 42, train, visual, grid["checkpoints"], record)
    print("TUNE_DONE", flush=True)


def export_demo_scores(path: Path, model, users: dict[str, str]) -> None:
    """Scores of every article for the anonymous demo profiles; customer ids are not written."""
    known = {name: user for name, user in users.items() if user in model._user_to_idx}
    pack = model._gpu_pack
    index = [model._user_to_idx[u] for u in known.values()]
    scores = pack["user_factors"][index] @ pack["item_factors"].T
    scores += pack["user_visual"][index] @ (pack["features"] @ pack["projection"].T).T
    np.savez_compressed(path, model="VBPR", profiles=np.array(list(known)),
                        article_ids=np.asarray(model._idx_to_item, np.int64),
                        scores=scores.detach().cpu().numpy().astype(np.float32))


def final_vbpr(out: Path, judge: Judge, train, visual, seeds, demo_users: dict[str, str]) -> None:
    params = best_params(out)
    blank = VisualFeatures(article_ids=visual.article_ids, vectors=np.zeros_like(visual.vectors),
                           source={"note": "visual term removed (all vectors zero)"})
    for seed in seeds:
        for variant, features in (("vbpr", visual), ("vbpr_no_visual", blank)):
            tag = f"{variant}_s{seed}"
            if (out / "per_user" / f"{tag}.json").exists():
                continue
            started = time.perf_counter()

            def record(model, epoch, tag=tag, started=started):
                everything, fresh = vbpr_lists(model, judge.users, judge.history)
                metrics, arrays = score(judge, everything, fresh)
                metrics |= {"params": params, "seconds": time.perf_counter() - started,
                            "visual_to_collaborative_std": visual_share(model)}
                save(out, tag, metrics, arrays, {"all": everything, "new": fresh}, judge.users)
                if tag == "vbpr_s42" and demo_users:
                    export_demo_scores(out / "demo_scores.npz", model, demo_users)

            fit_vbpr(params, seed, train, features, [params["iterations"]], record)
    print("VBPR_DONE", flush=True)


def baselines(out: Path, judge: Judge, train, seeds, threads: int, window: str) -> None:
    source = json.loads((_ROOT / "outputs/rq2_validation/baseline_results.json").read_text(encoding="utf-8"))
    chosen = {name: dict(record["best_params"]) for name, record in source["models"].items()}
    if window == "84d":
        chosen |= BEST_84D
    for name in ("popularity", "repurchase") if window == "full" else ():
        if (out / "per_user" / f"{name}.json").exists():
            continue
        frame = train
        if name == "repurchase":  # only the scored customers' histories matter; the pad needs recent sales
            names = train["customer_id"].cat.categories
            wanted = set(judge.users)
            mine = np.fromiter((c in wanted for c in names), dtype=bool, count=len(names))
            recent = train["t_dat"] >= train["t_dat"].max() - np.timedelta64(30, "D")
            frame = train.loc[mine[train["customer_id"].cat.codes.to_numpy()] | recent.to_numpy()]
        model = MODEL_REGISTRY[name](**chosen[name]).fit(frame)
        ranked = [int(i) for i in model._top] if name == "popularity" else [int(i) for i in model._popularity._top]
        everything = model.recommend(judge.users, 20)
        # Without earlier purchases, repurchase has only its popularity pad left.
        fresh = {u: top_new(ranked, judge.history.get(u, set())) for u in judge.users}
        metrics, arrays = score(judge, everything, fresh)
        save(out, name, metrics | {"params": chosen[name]}, arrays, {"all": everything, "new": fresh}, judge.users)
        del model, frame
        gc.collect()
    for seed in seeds:
        for name in ("als", "bpr"):
            tag = f"{name}_s{seed}"
            if (out / "per_user" / f"{tag}.json").exists():
                continue
            started = time.perf_counter()
            model = MODEL_REGISTRY[name](**chosen[name], random_state=seed, num_threads=threads).fit(train)
            everything = model.recommend(judge.users, 20)
            fresh = model.recommend(judge.users, 20, exclude_history=True)
            metrics, arrays = score(judge, everything, fresh)
            save(out, tag, metrics | {"params": chosen[name], "seconds": time.perf_counter() - started}, arrays,
                 {"all": everything, "new": fresh}, judge.users)
            del model
            gc.collect()
    print("BASELINES_DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("tune", "vbpr", "baselines"), required=True, nargs="+")
    ap.add_argument("--out", default=None, help="default: outputs/rq2_v11 or outputs/rq2_v11_84d")
    ap.add_argument("--vectors", default=str(_ROOT / "data/hm_vectors/hm_vectors"))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache", default=None, help="array cache of the frames (default: OUT/cache; holds customer ids)")
    ap.add_argument("--data", type=Path, default=None, help="folder of transactions_train.csv (default: data)")
    ap.add_argument("--window", choices=("full", "84d"), default="full", help="fit window of VBPR, ALS and BPR")
    ap.add_argument("--part", default="0/1", help="i/n: tune only every n-th grid configuration, starting at i")
    ap.add_argument("--demo-users", default=None,
                    help="JSON {profile: customer_id}: also export their seed-42 VBPR scores for the demo")
    args = ap.parse_args()
    out = Path(args.out) if args.out else _ROOT / "outputs" / ("rq2_v11" if args.window == "full" else "rq2_v11_84d")
    (out / "per_user").mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    train, validation = cache_validation_frames.load(Path(args.cache) if args.cache else cache_validation_frames.CACHE, args.data)
    judge = Judge(train, validation)
    np.savez_compressed(out / "users.npz", cold_user=judge.cold_user, has_new=judge.has_new)
    print(f"{time.strftime('%H:%M')} data ready: {len(judge.users)} customers, "
          f"{int(judge.has_new.sum())} with an article new to them", flush=True)
    if args.window == "84d":  # the judge keeps the whole history, so "new" means the same in both windows
        train = train.loc[train["t_dat"] >= np.datetime64(WINDOW_START)].copy()
        train["customer_id"] = train["customer_id"].cat.remove_unused_categories()
        gc.collect()
    visual = load_visual_features(args.vectors) if {"tune", "vbpr"} & set(args.stage) else None
    if "tune" in args.stage:
        tune(out, judge, train, visual, args.part, args.window)
    if "vbpr" in args.stage:
        final_vbpr(out, judge, train, visual, seeds,
                   json.loads(Path(args.demo_users).read_text(encoding="utf-8")) if args.demo_users else {})
    if "baselines" in args.stage:
        baselines(out, judge, train, seeds, args.threads, args.window)


if __name__ == "__main__":
    main()
