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
from src.data.split import load_split_config, split_transactions
from src.eval.ranking import (
    cold_item_ids,
    item_purchase_counts,
    map_overall_and_cold,
    truth_by_user,
)
from src.eval.runlog import write_run_log
from src.models import MODEL_REGISTRY
from src.models.tuning import DEFAULT_TRIAL_BUDGET, iter_trials


def _parse_seeds(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def _load_transactions(data_dir: Path, nrows: int | None) -> pd.DataFrame:
    path = data_dir / "transactions_train.csv"
    return pd.read_csv(
        path,
        usecols=["t_dat", "customer_id", "article_id"],
        dtype={"article_id": "int32", "customer_id": "category"},
        parse_dates=["t_dat"],
        nrows=nrows,
    )


def _build_model(name: str, params: dict[str, Any], seed: int):
    cls = MODEL_REGISTRY[name]
    kwargs = dict(params)
    if name in {"als", "bpr"}:
        kwargs["random_state"] = seed
    return cls(**kwargs)


def _evaluate(
    model_name: str,
    params: dict[str, Any],
    fit_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    k: int,
    seed: int,
    cold_max: int,
) -> dict[str, float]:
    model = _build_model(model_name, params, seed)
    model.fit(fit_df)
    truth = truth_by_user(eval_df)
    user_ids = list(truth.keys())
    recs = model.recommend(user_ids, k=k)
    counts = item_purchase_counts(fit_df)
    seen_in_eval = set().union(*truth.values()) if truth else set()
    cold = cold_item_ids(counts, cold_max, also_check=seen_in_eval)
    return map_overall_and_cold(recs, truth, cold_items=cold, k=k)


def _tune(
    model_name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    k: int,
    seed: int,
    cold_max: int,
    trial_budget: int,
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    trials: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_score = float("-inf")
    for params in iter_trials(model_name, trial_budget):
        metrics = _evaluate(
            model_name,
            params,
            train,
            validation,
            k=k,
            seed=seed,
            cold_max=cold_max,
        )
        score = metrics["map@12"]
        trials.append({"params": params, "metrics": metrics})
        if score > best_score:
            best_score = score
            best_params = params
    assert best_params is not None
    return best_params, best_score, trials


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

    print("Loading transactions…")
    tx = _load_transactions(Path(args.data), args.nrows)
    train, validation, test = split_transactions(tx, split_cfg)
    print(
        f"rows train={len(train):,} val={len(validation):,} test={len(test):,} "
        f"(test unused unless --final)"
    )
    if len(train) == 0 or len(validation) == 0:
        raise SystemExit("train or validation is empty; check --nrows / split dates vs data range")
    if args.final and len(test) == 0:
        raise SystemExit("test split is empty; cannot run --final")

    table_rows: list[dict[str, Any]] = []
    all_results: dict[str, Any] = {
        "split": split_cfg,
        "cold_item_max_train_purchases": cold_max,
        "trial_budget": args.trial_budget,
        "seeds": seeds,
        "nrows": args.nrows,
        "final": args.final,
        "models": {},
    }

    tune_seed = seeds[0]
    for model_name in model_names:
        print(f"\n== {model_name}: tuning on validation ({args.trial_budget} trials) ==")
        best_params, best_val, trials = _tune(
            model_name,
            train,
            validation,
            k=k,
            seed=tune_seed,
            cold_max=int(cold_max),
            trial_budget=args.trial_budget,
        )
        print(f"best val MAP@{k}={best_val:.5f} params={best_params}")

        val_maps: list[float] = []
        val_cold: list[float] = []
        val_warm: list[float] = []
        for seed in seeds:
            metrics = _evaluate(
                model_name,
                best_params,
                train,
                validation,
                k=k,
                seed=seed,
                cold_max=int(cold_max),
            )
            val_maps.append(metrics["map@12"])
            val_cold.append(metrics["map@12_cold"])
            val_warm.append(metrics["map@12_warm"])

        m, s = _mean_std(val_maps)
        cm, cs = _mean_std(val_cold)
        wm, ws = _mean_std(val_warm)
        val_row = {
            "model": model_name,
            "split": "validation",
            "map@12_mean": m,
            "map@12_std": s,
            "map@12_cold_mean": cm,
            "map@12_cold_std": cs,
            "map@12_warm_mean": wm,
            "map@12_warm_std": ws,
            "best_params": best_params,
        }
        table_rows.append(val_row)
        model_record: dict[str, Any] = {
            "best_params": best_params,
            "tune_best_map@12": best_val,
            "trials": trials,
            "validation": val_row,
        }

        if args.final:
            print(f"== {model_name}: FINAL refit on train+val, score test once per seed ==")
            fit_df = pd.concat([train, validation], ignore_index=True)
            test_maps: list[float] = []
            test_cold: list[float] = []
            test_warm: list[float] = []
            for seed in seeds:
                metrics = _evaluate(
                    model_name,
                    best_params,
                    fit_df,
                    test,
                    k=k,
                    seed=seed,
                    cold_max=int(cold_max),
                )
                test_maps.append(metrics["map@12"])
                test_cold.append(metrics["map@12_cold"])
                test_warm.append(metrics["map@12_warm"])
            tm, ts = _mean_std(test_maps)
            tcm, tcs = _mean_std(test_cold)
            twm, tws = _mean_std(test_warm)
            test_row = {
                "model": model_name,
                "split": "test",
                "map@12_mean": tm,
                "map@12_std": ts,
                "map@12_cold_mean": tcm,
                "map@12_cold_std": tcs,
                "map@12_warm_mean": twm,
                "map@12_warm_std": tws,
                "best_params": best_params,
            }
            table_rows.append(test_row)
            model_record["test"] = test_row

        all_results["models"][model_name] = model_record

    table_text = _format_table(table_rows)
    table_path = out_dir / "baseline_map12.tsv"
    table_path.write_text(table_text, encoding="utf-8")
    results_path = out_dir / "baseline_results.json"
    results_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")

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
        },
        seed=seeds[0],
        metrics=metrics_summary,
        cwd=_ROOT,
    )

    print("\nMAP@12 table (mean ± std over seeds; cold = items with ≤"
          f"{cold_max} purchases in the fit window):")
    print(table_text)
    print(f"written: {table_path}")
    print(f"written: {results_path}")


if __name__ == "__main__":
    main()
