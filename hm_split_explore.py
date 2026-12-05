"""H&M time-based split and cold-start statistics.

Run in a Kaggle notebook with the H&M competition data attached, or locally:

    python hm_split_explore.py --data /kaggle/input/h-and-m-personalized-fashion-recommendations --out out

Quick trial on the first 2 million rows (dates will be early ones, only to test the code):

    python hm_split_explore.py --data <dir> --out out_trial --nrows 2000000

It writes two files into --out: split_config.json (the dates) and split_report.txt
(everything printed). Send the contents of split_report.txt back; never the data.
"""
import argparse
import json
import os

import pandas as pd

K = 12
SEED = 42


def ap_at_k(rec, rel, k=K):
    """Average precision at k, as in the Kaggle MAP@12 metric."""
    hits, total = 0, 0.0
    for i, item in enumerate(rec[:k]):
        if item in rel:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(rel), k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with transactions_train.csv and articles.csv")
    ap.add_argument("--out", default="out")
    ap.add_argument("--test_days", type=int, default=7)
    ap.add_argument("--val_days", type=int, default=7)
    ap.add_argument("--nrows", type=int, default=None, help="read only the first N rows (trial runs)")
    ap.add_argument("--n_weeks", type=int, default=8, help="how many last weeks to use in the week-to-week check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    lines = []

    def say(text=""):
        print(text)
        lines.append(str(text))

    tx = pd.read_csv(
        os.path.join(a.data, "transactions_train.csv"),
        usecols=["t_dat", "customer_id", "article_id"],
        dtype={"article_id": "int32", "customer_id": "category"},
        parse_dates=["t_dat"],
        nrows=a.nrows,
    )
    articles = pd.read_csv(os.path.join(a.data, "articles.csv"), usecols=["article_id"])

    say("== 1. The data ==")
    say(f"transactions: {len(tx):,}")
    say(f"first date: {tx.t_dat.min().date()}   last date: {tx.t_dat.max().date()}")
    say(f"customers with a purchase: {tx.customer_id.nunique():,}")
    say(f"articles bought at least once: {tx.article_id.nunique():,} of {len(articles):,} in the catalogue")
    weekly = tx.groupby(tx.t_dat.dt.to_period("W")).size()
    say("transactions per week, last 8 weeks:")
    say(weekly.tail(8).to_string())

    say()
    say("== 2. The split (test = last days, validation = the days before, train = everything older) ==")
    last = tx.t_dat.max().normalize()
    one = pd.Timedelta(days=1)
    test_end = last
    test_start = test_end - (a.test_days - 1) * one
    val_end = test_start - one
    val_start = val_end - (a.val_days - 1) * one
    train_end = val_start - one

    train = tx[tx.t_dat <= train_end]
    val = tx[(tx.t_dat >= val_start) & (tx.t_dat <= val_end)]
    test = tx[(tx.t_dat >= test_start) & (tx.t_dat <= test_end)]
    for name, part in (("train", train), ("validation", val), ("test", test)):
        assert len(part) > 0, f"{name} is empty"
    assert train.t_dat.max() < val.t_dat.min() <= val.t_dat.max() < test.t_dat.min(), "periods overlap"
    say(f"train:      up to {train_end.date()}   rows {len(train):,}")
    say(f"validation: {val_start.date()} to {val_end.date()}   rows {len(val):,}")
    say(f"test:       {test_start.date()} to {test_end.date()}   rows {len(test):,}")
    say("no overlap between the three periods: checked")

    say()
    say("== 3. Cold-start items (purchases in test whose item has few purchases in train) ==")
    counts = train.article_id.value_counts()
    never_seen = len(articles) - train.article_id.nunique()
    say(f"catalogue articles with zero purchases in train: {never_seen:,}")
    test_item_count = test.article_id.map(counts).fillna(0)
    for n in (0, 1, 4, 9, 19):
        share = (test_item_count <= n).mean()
        say(f"share of test purchases whose item has at most {n} purchases in train: {share:.1%}")

    say()
    say("== 4. Cold-start users ==")
    test_users = pd.Index(test.customer_id.unique())
    train_users = pd.Index(train.customer_id.unique())
    new_users = (~test_users.isin(train_users)).mean()
    say(f"users who buy in the test period: {len(test_users):,}")
    say(f"share of them with no purchase in train: {new_users:.1%}")

    say()
    say("== 5. Sanity baseline: most popular items of the last 7 days of train, same list for everyone ==")
    recent = train[train.t_dat > train_end - 7 * one]
    top = list(recent.article_id.value_counts().head(K).index)
    truth = val.groupby("customer_id", observed=True).article_id.apply(set)
    score = sum(ap_at_k(top, rel) for rel in truth) / len(truth)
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
        return sum(ap_at_k(top_items, r) for r in rel) / len(rel)

    say()
    say("== 6. Horizon check: does a gap between the training data and the test week change the score? ==")
    say("Same popularity baseline, same test week. Only the age of the training data changes.")
    gap_map = pop_map(train_end - 6 * one, train_end, test_start, test_end)
    nogap_map = pop_map(val_end - 6 * one, val_end, test_start, test_end)
    say(f"validation week, list from the last 7 days of train (gap 0 days): MAP@{K} = {score:.5f}")
    say(f"test week, list from the last 7 days of train (gap {a.val_days} days):      MAP@{K} = {gap_map:.5f}")
    say(f"test week, list from the last 7 days of validation (gap 0 days):  MAP@{K} = {nogap_map:.5f}")
    say("If the second number is clearly lower than the third, refit on train+validation before the test run.")

    say()
    say(f"== 7. Week-to-week check: the same baseline on each of the last {a.n_weeks} weeks (gap 0 days) ==")
    week_scores = []
    for i in range(a.n_weeks):
        w_end = last - 7 * i * one
        w_start = w_end - 6 * one
        if w_start - 7 * one < tx.t_dat.min():
            break
        s = pop_map(w_start - 7 * one, w_start - one, w_start, w_end)
        week_scores.append(s)
        say(f"week {w_start.date()} to {w_end.date()}: MAP@{K} = {s:.5f}")
    if len(week_scores) > 1:
        ws = pd.Series(week_scores)
        say(f"mean {ws.mean():.5f}   std {ws.std():.5f}   min {ws.min():.5f}   max {ws.max():.5f}")
        say("A std that is large next to the differences you hope to show means one test week is not enough evidence.")

    say()
    say("== 8. Cold-start items again, counted on train + validation (use this for the final test run) ==")
    counts_tv = pd.concat([train.article_id, val.article_id]).value_counts()
    test_item_count_tv = test.article_id.map(counts_tv).fillna(0)
    for n in (0, 1, 4, 9, 19):
        share = (test_item_count_tv <= n).mean()
        say(f"share of test purchases whose item has at most {n} purchases in train+validation: {share:.1%}")

    cfg = {
        "train_end": str(train_end.date()),
        "val_start": str(val_start.date()),
        "val_end": str(val_end.date()),
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
        "k": K,
        "seed": SEED,
        "cold_item_max_train_purchases": None,
        "cold_user_rule": None,
    }
    with open(os.path.join(a.out, "split_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(a.out, "split_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    say()
    say(f"written: {a.out}/split_config.json and {a.out}/split_report.txt")
    say("The two cold-start fields are null on purpose: the team chooses them after reading section 3 and 4.")


if __name__ == "__main__":
    main()
