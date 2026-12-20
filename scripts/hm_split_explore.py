"""H&M time-based split and cold-start statistics.

Run in a Kaggle notebook with the H&M competition data attached, or locally:

    python scripts/hm_split_explore.py --data /path/to/h-and-m-personalized-fashion-recommendations --out outputs/split

Quick trial on the first 2 million rows (dates will be early ones, only to test the code):

    python scripts/hm_split_explore.py --data <dir> --out outputs/split_trial --nrows 2000000

It writes two files into --out: split_config.json (the dates) and split_report.txt
(everything printed). Send the contents of split_report.txt back; never the data.

The test week is not inspected unless --final is passed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from datetime import date

import pandas as pd

# Allow running as `python scripts/hm_split_explore.py` without installing the package.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.split import load_split_config, make_split_config, split_transactions
from src.data.transactions import load_transactions
from src.eval.metrics import average_precision_at_k
from src.eval.runlog import write_run_log

K = 12
SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with transactions_train.csv and articles.csv")
    ap.add_argument("--out", default="outputs/split")
    ap.add_argument("--test_days", type=int, default=7)
    ap.add_argument("--val_days", type=int, default=7)
    ap.add_argument("--nrows", type=int, default=None, help="read only the first N rows (trial runs)")
    ap.add_argument(
        "--n_weeks",
        type=int,
        default=8,
        help="how many weeks (ending at the end of validation) for the week-to-week check",
    )
    ap.add_argument("--final", action="store_true", help="also look at the test period (final run only)")
    ap.add_argument(
        "--split-config",
        default=str(_ROOT / "configs" / "split_config.json"),
        help="frozen split used when --final is not set",
    )
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def say(text: object = "") -> None:
        print(text)
        lines.append(str(text))

    data_dir = Path(a.data)
    if a.final:
        tx = pd.read_csv(
            data_dir / "transactions_train.csv",
            usecols=["t_dat", "customer_id", "article_id"],
            dtype={"article_id": "int32", "customer_id": "category"},
            parse_dates=["t_dat"],
            nrows=a.nrows,
        )
    else:
        cfg = load_split_config(a.split_config)
        tx = load_transactions(
            data_dir / "transactions_train.csv",
            exclude_from=date.fromisoformat(str(cfg["test_start"])),
            nrows=a.nrows,
        )
    articles = pd.read_csv(data_dir / "articles.csv", usecols=["article_id"])

    say("== 1. The data ==")
    say(f"transactions: {len(tx):,}")
    say(f"first date: {tx.t_dat.min().date()}   last date: {tx.t_dat.max().date()}")
    say(f"customers with a purchase: {tx.customer_id.nunique():,}")
    say(f"articles bought at least once: {tx.article_id.nunique():,} of {len(articles):,} in the catalogue")
    weekly = tx.groupby(tx.t_dat.dt.to_period("W")).size()
    say("transactions per week, last 8 weeks:")
    say(weekly.tail(8).to_string())

    say()
    say("== 2. The split (train, then the validation week) ==")
    one = pd.Timedelta(days=1)
    if a.final:
        last = tx.t_dat.max().normalize().date()
        cfg = make_split_config(last, test_days=a.test_days, val_days=a.val_days, k=K, seed=SEED)
    train, val, test = split_transactions(tx, cfg)
    train_end = pd.Timestamp(cfg["train_end"])
    val_start = pd.Timestamp(cfg["val_start"])
    val_end = pd.Timestamp(cfg["val_end"])
    for name, part in (("train", train), ("validation", val)):
        assert len(part) > 0, f"{name} is empty"
    assert train.t_dat.max() < val.t_dat.min() <= val.t_dat.max()
    if a.final:
        assert len(test) > 0, "test is empty"
        assert val.t_dat.max() < test.t_dat.min(), "periods overlap"
    say(f"train:      up to {cfg['train_end']}   rows {len(train):,}")
    say(f"validation: {cfg['val_start']} to {cfg['val_end']}   rows {len(val):,}")
    if a.final:
        say(f"test:       {cfg['test_start']} to {cfg['test_end']}   rows {len(test):,}")
    else:
        say("Reserved test week is not loaded.")
    say("no overlap between the loaded periods: checked")

    say()
    say("== 3. Cold-start items (validation purchases whose item has few purchases in train) ==")
    say("The test period is not looked at here. Use --final only for the last run.")
    counts = train.article_id.value_counts()
    never_seen = len(articles) - train.article_id.nunique()
    say(f"catalogue articles with zero purchases in train: {never_seen:,}")
    val_item_count = val.article_id.map(counts).fillna(0)
    for n in (0, 1, 4, 9, 19):
        share = (val_item_count <= n).mean()
        say(f"share of validation purchases whose item has at most {n} purchases in train: {share:.1%}")

    say()
    say("== 4. Cold-start users (validation period) ==")
    val_users = pd.Index(val.customer_id.unique())
    train_users = pd.Index(train.customer_id.unique())
    new_users = (~val_users.isin(train_users)).mean()
    say(f"users who buy in the validation period: {len(val_users):,}")
    say(f"share of them with no purchase in train: {new_users:.1%}")

    say()
    say("== 5. Sanity baseline: most popular items of the last 7 days of train, same list for everyone ==")
    recent = train[train.t_dat > train_end - 7 * one]
    top = list(recent.article_id.value_counts().head(K).index)
    truth = val.groupby("customer_id", observed=True).article_id.apply(set)
    score = sum(average_precision_at_k(top, rel, K) for rel in truth) / len(truth)
    say(f"MAP@{K} on the validation period over {len(truth):,} users: {score:.5f}")
    say("A very small number is normal. Zero, or a number that looks large, means a bug in the split.")

    def pop_map(rec_start, rec_end, eval_start, eval_end):
        """MAP@12 of 'most popular items in the recommendation window' on the evaluation window."""
        recent_part = tx[(tx.t_dat >= rec_start) & (tx.t_dat <= rec_end)]
        top_items = list(recent_part.article_id.value_counts().head(K).index)
        rel = (
            tx[(tx.t_dat >= eval_start) & (tx.t_dat <= eval_end)]
            .groupby("customer_id", observed=True)
            .article_id.apply(set)
        )
        return sum(average_precision_at_k(top_items, r, K) for r in rel) / len(rel)

    say()
    say("== 6. Horizon check on the validation week (the test week is not used) ==")
    say("Same popularity baseline, same validation week. Only the age of the list changes.")
    gap_map = pop_map(val_start - 14 * one, val_start - 8 * one, val_start, val_end)
    say(f"list from the 7 days right before the week (gap 0 days): MAP@{K} = {score:.5f}")
    say(f"list from the 7 days before that (gap 7 days):           MAP@{K} = {gap_map:.5f}")
    say("A clear drop with the gap means: before the test run, refit on train+validation so the gap is 0.")

    say()
    say(
        f"== 7. Week-to-week check: the same baseline on {a.n_weeks} weeks "
        "up to the end of validation (gap 0 days) =="
    )
    week_scores = []
    for i in range(a.n_weeks):
        w_end = val_end - 7 * i * one
        w_start = w_end - 6 * one
        if w_start - 7 * one < tx.t_dat.min():
            break
        s = pop_map(w_start - 7 * one, w_start - one, w_start, w_end)
        week_scores.append(s)
        say(f"week {w_start.date()} to {w_end.date()}: MAP@{K} = {s:.5f}")
    if len(week_scores) > 1:
        ws = pd.Series(week_scores)
        say(f"mean {ws.mean():.5f}   std {ws.std():.5f}   min {ws.min():.5f}   max {ws.max():.5f}")
        say(
            "A std that is large next to the differences you hope to show "
            "means one test week is not enough evidence."
        )

    if a.final:
        say()
        say("== 8. FINAL RUN ONLY: cold-start counted on train + validation, looking at the test period ==")
        counts_tv = pd.concat([train.article_id, val.article_id]).value_counts()
        test_item_count_tv = test.article_id.map(counts_tv).fillna(0)
        for n in (0, 1, 4, 9, 19):
            share = (test_item_count_tv <= n).mean()
            say(
                f"share of test purchases whose item has at most {n} "
                f"purchases in train+validation: {share:.1%}"
            )
        test_users_f = pd.Index(test.customer_id.unique())
        fit_users = pd.Index(pd.concat([train.customer_id, val.customer_id]).unique())
        say(
            f"share of test users with no purchase in train+validation: "
            f"{(~test_users_f.isin(fit_users)).mean():.1%}"
        )

    with (out_dir / "split_config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    with (out_dir / "split_report.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    write_run_log(
        out_dir / "runs" / "hm_split_explore.json",
        config={
            "data": str(data_dir),
            "out": str(out_dir),
            "nrows": a.nrows,
            "final": a.final,
            "split": cfg,
        },
        seed=SEED,
        metrics={"map@12_val_popularity": float(score)},
        cwd=_ROOT,
    )

    say()
    say(f"written: {out_dir}/split_config.json and {out_dir}/split_report.txt")
    say("Cold-start rules in the written config are the locked project values.")


if __name__ == "__main__":
    main()
