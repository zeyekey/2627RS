"""Tune and evaluate RQ2 ranking baselines under the locked H&M split.

Protocol:
  - Hyperparameter search scores the validation week only (equal trial budget).
  - Cold-start item counts come from the fit window (train, or train+val with --final).
  - The test week is evaluated only when --final is passed (single shot after refit).

Unobserved purchases are unknown, not negatives (implicit feedback / MNAR).

Examples:

    python scripts/run_baselines.py --data data --out outputs/baselines --nrows 2000000
    python scripts/run_baselines.py --data data --out outputs/baselines --final
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Avoid OpenBLAS oversubscription inside implicit's native solvers.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_config
from src.data.split import load_split_config
from src.data.transactions import load_validation_frames
from src.eval.ranking import cold_item_ids, item_purchase_counts, slice_metrics, truth_by_user
from src.eval.runlog import write_run_log
from src.models import MODEL_REGISTRY
from src.models.hybrid import select_demo_users
from src.models.tuning import DEFAULT_TRIAL_BUDGET, iter_trials
from src.models.visual import load_visual_features


def _parse_seeds(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def _catalogue_size(data_dir: Path, configured: int) -> int:
    articles = data_dir / "articles.csv"
    if not articles.exists():
        return configured
    count = len(pd.read_csv(articles, usecols=["article_id"]))
    return count if count > 0 else configured


def _build_model(name: str, params: dict[str, Any], seed: int, visual: Any = None):
    cls = MODEL_REGISTRY[name]
    kwargs = dict(params)
    if name in {"als", "bpr", "vbpr"}:
        kwargs["random_state"] = seed
    if name in {"als", "bpr"}:
        kwargs.setdefault("num_threads", int(os.environ.get("RQ2_THREADS", "8")))
    model = cls(**kwargs)
    if name == "vbpr":
        if visual is None:
            raise RuntimeError("vbpr requires --vectors")
        model.set_visual(visual)
    return model


def _evaluate(
    model_name: str,
    params: dict[str, Any],
    fit_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    seed: int,
    cold_max: int,
    ks: list[int],
    beyond_ks: list[int],
    catalogue_size: int,
    visual: Any = None,
) -> dict[str, float]:
    model = _build_model(model_name, params, seed, visual)
    model.fit(fit_df)
    truth = truth_by_user(eval_df)
    user_ids = list(truth.keys())
    recs = model.recommend(user_ids, k=max(ks))
    counts = item_purchase_counts(fit_df)
    seen_in_eval = set().union(*truth.values()) if truth else set()
    cold = cold_item_ids(counts, cold_max, also_check=seen_in_eval)
    train_users = set(fit_df["customer_id"].unique())
    cold_users = {user for user in truth if user not in train_users}
    return slice_metrics(
        recs,
        truth,
        cold_items=cold,
        cold_users=cold_users,
        ks=ks,
        beyond_ks=beyond_ks,
        catalogue_size=catalogue_size,
    )


def _tune(
    model_name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    seed: int,
    cold_max: int,
    trial_budget: int,
    ks: list[int],
    beyond_ks: list[int],
    catalogue_size: int,
    visual: Any = None,
    checkpoint: Path | None = None,
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    trials: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_score = float("-inf")
    done_params: set[str] = set()
    if checkpoint is not None and checkpoint.exists():
        prior = json.loads(checkpoint.read_text(encoding="utf-8"))
        if prior.get("model") == model_name:
            trials = list(prior.get("trials", []))
            for row in trials:
                done_params.add(json.dumps(row["params"], sort_keys=True))
                score = float(row["metrics"]["map@12"])
                if score > best_score:
                    best_score = score
                    best_params = row["params"]
            if trials:
                print(
                    f"  resumed {len(trials)} finished trial(s); best map@12={best_score:.5f}",
                    flush=True,
                )
    for trial_index, params in enumerate(iter_trials(model_name, trial_budget), start=1):
        key = json.dumps(params, sort_keys=True)
        if key in done_params:
            print(f"  trial {trial_index}/{trial_budget} skipped (checkpoint) {params}", flush=True)
            continue
        print(f"  trial {trial_index}/{trial_budget} {params}", flush=True)
        metrics = _evaluate(
            model_name,
            params,
            train,
            validation,
            seed=seed,
            cold_max=cold_max,
            ks=ks,
            beyond_ks=beyond_ks,
            catalogue_size=catalogue_size,
            visual=visual,
        )
        score = metrics["map@12"]
        print(f"  trial {trial_index} map@12={score:.5f}", flush=True)
        trials.append({"params": params, "metrics": metrics})
        done_params.add(key)
        if score > best_score:
            best_score = score
            best_params = params
        if checkpoint is not None and best_params is not None:
            checkpoint.write_text(
                json.dumps(
                    {
                        "model": model_name,
                        "best_params": best_params,
                        "best_map@12": best_score,
                        "trials": trials,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
    assert best_params is not None
    return best_params, best_score, trials


def _average_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    averaged: dict[str, float] = {}
    for key in keys:
        mean, std = _mean_std([float(row[key]) for row in rows])
        averaged[f"{key}_mean"] = mean
        averaged[f"{key}_std"] = std
    return averaged


def _legacy_rows(all_results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, record in all_results["models"].items():
        for split_name in ("validation", "test"):
            block = record.get(split_name)
            if not block:
                continue
            rows.append(
                {
                    "model": name,
                    "split": split_name,
                    "map@12_mean": block["map@12_mean"],
                    "map@12_std": block["map@12_std"],
                    "map@12_cold_mean": block["map@12_cold_mean"],
                    "map@12_cold_std": block["map@12_cold_std"],
                    "map@12_warm_mean": block["map@12_warm_mean"],
                    "map@12_warm_std": block["map@12_warm_std"],
                    "best_params": block["best_params"],
                }
            )
    return rows


def _metrics_table(all_results: dict[str, Any], keys: list[str]) -> str:
    headers = ["model", "split", *keys]
    lines = ["\t".join(headers)]
    for name, record in all_results["models"].items():
        for split_name in ("validation", "test"):
            block = record.get(split_name)
            if not block:
                continue
            metrics = block.get("metrics", {})
            cells = [name, split_name]
            for key in keys:
                value = metrics.get(key)
                cells.append("" if value is None else f"{float(value):.5f}")
            lines.append("\t".join(cells))
    return "\n".join(lines) + "\n"


def _write_tables(out_dir: Path, all_results: dict[str, Any]) -> None:
    legacy = _legacy_rows(all_results)
    (out_dir / "baseline_map12.tsv").write_text(_format_table(legacy), encoding="utf-8")
    metric_keys = [
        "map@10_mean",
        "map@12_mean",
        "map@20_mean",
        "recall@10_mean",
        "recall@12_mean",
        "recall@20_mean",
        "map@12_cold_mean",
        "map@12_warm_mean",
        "map@12_cold_user_mean",
        "coverage@10_mean",
        "coverage@20_mean",
        "gini@10_mean",
        "gini@20_mean",
    ]
    (out_dir / "baseline_metrics.tsv").write_text(
        _metrics_table(all_results, metric_keys),
        encoding="utf-8",
    )
    cold_keys = [
        "map@12_mean",
        "map@12_cold_mean",
        "map@12_warm_mean",
        "map@12_cold_user_mean",
        "recall@12_cold_mean",
        "recall@12_cold_user_mean",
        "n_users_mean",
        "n_users_cold_item_mean",
        "n_users_cold_user_mean",
    ]
    (out_dir / "baseline_cold.tsv").write_text(_metrics_table(all_results, cold_keys), encoding="utf-8")
    (out_dir / "baseline_results.json").write_text(
        json.dumps(all_results, indent=2) + "\n",
        encoding="utf-8",
    )


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _format_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "model",
        "split",
        "map@12_mean",
        "map@12_std",
        "cold_mean",
        "cold_std",
        "warm_mean",
        "warm_std",
        "best_params",
    ]
    lines = ["\t".join(headers)]
    for row in rows:
        lines.append(
            "\t".join(
                [
                    str(row["model"]),
                    str(row["split"]),
                    f"{row['map@12_mean']:.5f}",
                    f"{row['map@12_std']:.5f}",
                    f"{row['map@12_cold_mean']:.5f}",
                    f"{row['map@12_cold_std']:.5f}",
                    f"{row['map@12_warm_mean']:.5f}",
                    f"{row['map@12_warm_std']:.5f}",
                    json.dumps(row["best_params"], sort_keys=True),
                ]
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="folder with transactions_train.csv")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs/baselines")
    ap.add_argument("--nrows", type=int, default=None, help="trial mode: read only first N rows")
    ap.add_argument("--trial-budget", type=int, default=DEFAULT_TRIAL_BUDGET)
    ap.add_argument("--seeds", default="42,43,44,45,46", help="comma-separated seeds for mean/std")
    ap.add_argument(
        "--models",
        default="popularity,repurchase,als,bpr",
        help="comma-separated model names",
    )
    ap.add_argument(
        "--cold-item-max",
        type=int,
        default=None,
        help="max train purchases to count an item as cold-start (default: split config or 0)",
    )
    ap.add_argument(
        "--final",
        action="store_true",
        help="refit on train+validation and score the test week once (after val tuning)",
    )
    ap.add_argument("--vectors", default=None, help="hm_vectors folder; required when vbpr is in --models")
    ap.add_argument("--append", action="store_true", help="keep models already written in --out")
    args = ap.parse_args()

    cfg = load_config(args.config)
    split_path = cfg["paths"].get("split_config_file", _ROOT / "configs" / "split_config.json")
    split_cfg = load_split_config(split_path)
    k = int(cfg.get("k", split_cfg.get("k", 12)))
    seeds = _parse_seeds(args.seeds)
    model_names = [name.strip() for name in args.models.split(",") if name.strip()]
    for name in model_names:
        if name not in MODEL_REGISTRY:
            raise SystemExit(f"unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}")

    cold_max = args.cold_item_max
    if cold_max is None:
        cold_max = split_cfg.get("cold_item_max_train_purchases")
    if cold_max is None:
        cold_max = 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ks = [int(value) for value in cfg.get("evaluation_ks", [10, 12, 20])]
    beyond_ks = [int(value) for value in cfg.get("beyond_accuracy_ks", [10, 20])]
    catalogue_size = _catalogue_size(Path(args.data), int(cfg.get("catalogue_size", 105542)))
    visual = load_visual_features(args.vectors) if args.vectors else None
    if "vbpr" in model_names and visual is None:
        raise SystemExit("vbpr requires --vectors pointing at the hm_vectors folder")

    print("Loading transactions...")
    train, validation, test = load_validation_frames(
        Path(args.data) / "transactions_train.csv",
        split_cfg,
        final=args.final,
        nrows=args.nrows,
    )
    print(f"rows train={len(train):,} val={len(validation):,}")
    if args.final:
        print(f"rows test={len(test):,}")
    if len(train) == 0 or len(validation) == 0:
        raise SystemExit("train or validation is empty; check --nrows / split dates vs data range")
    if args.final and len(test) == 0:
        raise SystemExit("test split is empty; cannot run --final")

    demo_users = select_demo_users(train, validation)
    (out_dir / "demo_users.json").write_text(
        json.dumps(demo_users, indent=2) + "\n",
        encoding="utf-8",
    )

    results_path = out_dir / "baseline_results.json"
    all_results: dict[str, Any] = {
        "split": split_cfg,
        "cold_item_max_train_purchases": cold_max,
        "cold_user_rule": split_cfg.get("cold_user_rule"),
        "trial_budget": args.trial_budget,
        "seeds": seeds,
        "nrows": args.nrows,
        "final": args.final,
        "catalogue_size": catalogue_size,
        "ks": ks,
        "beyond_accuracy_ks": beyond_ks,
        "selection_metric": "map@12",
        "seed_rule": "20 trials on seed 42; the winner is refit on seeds 42-46",
        "models": {},
    }
    if args.append and results_path.exists():
        prior = json.loads(results_path.read_text(encoding="utf-8"))
        all_results["models"] = prior.get("models", {})

    tune_seed = seeds[0]
    for model_name in model_names:
        print(f"\n== {model_name}: tuning on validation ({args.trial_budget} trials) ==", flush=True)
        best_params, best_val, trials = _tune(
            model_name,
            train,
            validation,
            seed=tune_seed,
            cold_max=int(cold_max),
            trial_budget=args.trial_budget,
            ks=ks,
            beyond_ks=beyond_ks,
            catalogue_size=catalogue_size,
            visual=visual,
            checkpoint=out_dir / f"{model_name}_trials.json",
        )
        print(f"best val MAP@{k}={best_val:.5f} params={best_params}", flush=True)

        val_runs: list[dict[str, float]] = []
        for seed in seeds:
            val_runs.append(
                _evaluate(
                    model_name,
                    best_params,
                    train,
                    validation,
                    seed=seed,
                    cold_max=int(cold_max),
                    ks=ks,
                    beyond_ks=beyond_ks,
                    catalogue_size=catalogue_size,
                    visual=visual,
                )
            )
        averaged = _average_metrics(val_runs)
        val_row = {
            "model": model_name,
            "split": "validation",
            "map@12_mean": averaged["map@12_mean"],
            "map@12_std": averaged["map@12_std"],
            "map@12_cold_mean": averaged["map@12_cold_mean"],
            "map@12_cold_std": averaged["map@12_cold_std"],
            "map@12_warm_mean": averaged["map@12_warm_mean"],
            "map@12_warm_std": averaged["map@12_warm_std"],
            "best_params": best_params,
            "metrics": averaged,
        }
        model_record: dict[str, Any] = {
            "best_params": best_params,
            "tune_best_map@12": best_val,
            "trials": trials,
            "validation": val_row,
        }

        if args.final:
            print(f"== {model_name}: FINAL refit on train+val, score test once per seed ==", flush=True)
            fit_df = pd.concat([train, validation], ignore_index=True)
            test_runs = [
                _evaluate(
                    model_name,
                    best_params,
                    fit_df,
                    test,
                    seed=seed,
                    cold_max=int(cold_max),
                    ks=ks,
                    beyond_ks=beyond_ks,
                    catalogue_size=catalogue_size,
                    visual=visual,
                )
                for seed in seeds
            ]
            test_avg = _average_metrics(test_runs)
            model_record["test"] = {
                "model": model_name,
                "split": "test",
                "map@12_mean": test_avg["map@12_mean"],
                "map@12_std": test_avg["map@12_std"],
                "map@12_cold_mean": test_avg["map@12_cold_mean"],
                "map@12_cold_std": test_avg["map@12_cold_std"],
                "map@12_warm_mean": test_avg["map@12_warm_mean"],
                "map@12_warm_std": test_avg["map@12_warm_std"],
                "best_params": best_params,
                "metrics": test_avg,
            }

        all_results["models"][model_name] = model_record
        _write_tables(out_dir, all_results)

    baselines = {
        name: record
        for name, record in all_results["models"].items()
        if name != "vbpr" and "validation" in record
    }
    if baselines:
        reference = max(baselines, key=lambda name: baselines[name]["validation"]["map@12_mean"])
        all_results["reference_model"] = reference
        all_results["reference_map@12"] = baselines[reference]["validation"]["map@12_mean"]
        if "vbpr" in all_results["models"]:
            vbpr_map = all_results["models"]["vbpr"]["validation"]["map@12_mean"]
            all_results["vbpr_minus_reference_map@12"] = vbpr_map - all_results["reference_map@12"]
        _write_tables(out_dir, all_results)

    table_rows = _legacy_rows(all_results)
    metrics_summary = {
        f"{row['model']}/{row['split']}/map@12_mean": row["map@12_mean"] for row in table_rows
    }
    write_run_log(
        out_dir / "runs" / "baselines.json",
        config={
            "data": str(Path(args.data)),
            "nrows": args.nrows,
            "final": args.final,
            "trial_budget": args.trial_budget,
            "seeds": seeds,
            "models": model_names,
            "cold_item_max_train_purchases": cold_max,
            "split": split_cfg,
            "k": k,
            "ks": ks,
            "catalogue_size": catalogue_size,
            "vectors": args.vectors,
        },
        seed=seeds[0],
        metrics=metrics_summary,
        cwd=_ROOT,
    )

    print("\nMAP@12 table (mean +/- std over seeds; cold = items with <= "
          f"{cold_max} purchases in the fit window):")
    print(_format_table(table_rows))
    print(f"written: {out_dir / 'baseline_map12.tsv'}")
    print(f"written: {results_path}")


if __name__ == "__main__":
    main()
