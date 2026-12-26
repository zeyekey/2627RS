"""Template-based demo scenarios: one user per profile template and a top-10 table.

Two steps around ``scripts/hybrid_demo.py``:

``select``
    Reads fit-window purchases only (``t_dat <= train_end``; validation and test
    rows are dropped while the file is read), picks one customer per template in
    ``configs/demo_scenarios.json`` and writes

    * ``scenario_users.json``: role -> customer id. This is the ``--demo-users``
      input of ``hybrid_demo.py``. It holds customer ids: keep it local, never
      commit it or put it in the report.
    * ``scenario_profiles.json``: role -> aggregate profile (counts, shares, the
      articles bought, no customer id).

``table``
    Joins a ``photo_to_candidates`` file, the ``personal_cascade/v1`` file that
    ``hybrid_demo.py`` wrote for those users, the profiles and ``articles.csv``
    into a report table: product type and colour per rank, without customer or
    article ids. Writes ``.md``, ``.csv`` and ``.json``.

Demo only. Not an offline metric. Runs on a CPU; ``select`` reads the
transactions file once.

    python scripts/demo_scenarios.py select --data D:/irs_proje --out-dir outputs/scenarios
    python scripts/hybrid_demo.py --data D:/irs_proje --candidates outputs/candidates/foto2_fashionclip.json \\
        --demo-users outputs/scenarios/scenario_users.json --model repurchase --light \\
        --out outputs/scenarios/cascade_repurchase.json
    python scripts/demo_scenarios.py table --candidates outputs/candidates/foto2_fashionclip.json \\
        --cascade outputs/scenarios/cascade_repurchase.json --profiles outputs/scenarios/scenario_profiles.json \\
        --articles D:/irs_proje/articles.csv --out outputs/scenarios/table_repurchase
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

COLD_ID = "new-shopper-demo"
RULES = {"cold", "dominant", "repeat"}
ATTRIBUTES = ("product_type_name", "product_group_name", "colour_group_name")
NOTE = "Demo only. Not an offline metric. No customer or article id appears in the table."


# ----------------------------------------------------------------------------- templates


def load_templates(path: str | Path) -> list[dict[str, Any]]:
    """Read and check the template list."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    templates = payload["templates"] if isinstance(payload, dict) else payload
    roles: set[str] = set()
    for template in templates:
        rule = template.get("rule")
        role = template.get("role")
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r} in template {role!r}")
        if not role or role in roles:
            raise ValueError(f"template roles must be unique and non-empty: {role!r}")
        roles.add(role)
        if rule == "dominant":
            for key in ("column", "value", "min_share"):
                if key not in template:
                    raise ValueError(f"template {role!r} needs {key!r}")
            if template["column"] not in ATTRIBUTES:
                raise ValueError(f"template {role!r}: column must be one of {ATTRIBUTES}")
        if rule == "repeat" and "min_repeat_share" not in template:
            raise ValueError(f"template {role!r} needs 'min_repeat_share'")
    return list(templates)


def load_articles(path: str | Path) -> pd.DataFrame:
    """article_id (int) -> product type, product group and colour."""
    frame = pd.read_csv(path, usecols=["article_id", *ATTRIBUTES], dtype={"article_id": "int64"})
    return frame.drop_duplicates("article_id").set_index("article_id")


# ----------------------------------------------------------------------------- select


def fit_window(frame: pd.DataFrame, train_end: str) -> pd.DataFrame:
    """Keep rows on or before ``train_end`` (the model's fit window)."""
    end = pd.Timestamp(train_end).normalize()
    return frame.loc[pd.to_datetime(frame["t_dat"]) <= end, ["t_dat", "customer_id", "article_id"]]


def _attribute_codes(article_ids: pd.Series, articles: pd.DataFrame, column: str) -> tuple[np.ndarray, list[str]]:
    """Small integer codes per row (memory-light on 31M rows); -1 = article not in articles.csv."""
    codes, uniques = pd.factorize(articles[column].fillna("Unknown"), sort=True)
    position = articles.index.get_indexer(article_ids.to_numpy(dtype="int64"))
    row_codes = np.full(len(position), -1, dtype=np.int32)
    found = position >= 0
    row_codes[found] = codes[position[found]].astype(np.int32)
    return row_codes, [str(u) for u in uniques]


def select_users(
    frame: pd.DataFrame,
    articles: pd.DataFrame,
    templates: Sequence[Mapping[str, Any]],
    *,
    train_end: str,
) -> tuple[dict[str, str], dict[str, dict[str, Any]], list[str]]:
    """Pick one customer per template from fit-window rows only.

    Returns (role -> customer id, role -> profile, roles with no match).
    Within a template the chosen customer is a typical match, not the most extreme one: the
    purchase count closest to the median of the matching customers, then the share closest to
    their median share, then the smallest id.
    Customer ids stay categorical until a customer is chosen, so a full H&M
    fit window fits in a laptop's memory.
    """
    rows = fit_window(frame, train_end)
    users: dict[str, str] = {}
    profiles: dict[str, dict[str, Any]] = {}
    unmatched: list[str] = []
    counts = rows.groupby("customer_id", observed=True).size()
    counts.index = counts.index.astype(str)
    distinct = rows.drop_duplicates(["customer_id", "article_id"]).groupby("customer_id", observed=True).size()
    distinct.index = distinct.index.astype(str)
    cached_codes: dict[str, tuple[pd.Series, list[str]]] = {}

    for template in templates:
        role, rule = template["role"], template["rule"]
        if rule == "cold":
            if COLD_ID in counts.index:
                raise ValueError(f"{COLD_ID!r} exists in the data")
            users[role] = COLD_ID
            profiles[role] = _profile(template, rows.iloc[0:0], articles, train_end)
            continue
        pool = counts[counts >= int(template.get("min_purchases", 1))]
        if pool.empty:
            unmatched.append(role)
            continue
        if rule == "dominant":
            column = template["column"]
            if column not in cached_codes:
                cached_codes[column] = _attribute_codes(rows["article_id"], articles, column)
            codes, names = cached_codes[column]
            if template["value"] not in names:
                unmatched.append(role)
                continue
            mask = codes == names.index(template["value"])
            hits = rows.loc[mask].groupby("customer_id", observed=True).size()
            hits.index = hits.index.astype(str)
            share = hits.reindex(pool.index).fillna(0) / pool
            share = share[share >= float(template["min_share"])]
        else:  # repeat
            repeat = (pool - distinct.reindex(pool.index)) / pool
            share = repeat[repeat >= float(template["min_repeat_share"])]
        if share.empty:
            unmatched.append(role)
            continue
        ranked = pd.DataFrame({"share": share.to_numpy(), "n": pool.reindex(share.index).to_numpy(),
                               "customer_id": share.index.to_numpy()})
        ranked["n_gap"] = (ranked["n"] - ranked["n"].median()).abs()
        ranked["share_gap"] = (ranked["share"] - ranked["share"].median()).abs().round(9)  # exact ties -> id
        ranked = ranked.sort_values(["n_gap", "share_gap", "customer_id"])
        chosen = str(ranked["customer_id"].iloc[0])
        users[role] = chosen
        own = rows.loc[(rows["customer_id"] == chosen).to_numpy()]   # categorical compare: no 31M strings
        profiles[role] = _profile(template, own, articles, train_end)
    return users, profiles, unmatched


def _top(values: pd.Series, n: int) -> list[dict[str, Any]]:
    counts = values.value_counts()
    total = int(counts.sum())
    ranked = sorted(counts.items(), key=lambda item: (-item[1], str(item[0])))[:n]
    return [{"value": str(name), "share": round(count / total, 3)} for name, count in ranked]


def _profile(template: Mapping[str, Any], rows: pd.DataFrame, articles: pd.DataFrame,
             train_end: str) -> dict[str, Any]:
    """Counts and shares only: no customer id."""
    profile: dict[str, Any] = {
        "label": template.get("label", template["role"]),
        "short": template.get("short", template.get("label", template["role"])),
        "rule": template["rule"],
        "n_purchases": int(len(rows)),
    }
    if rows.empty:
        profile.update(
            {"n_distinct_articles": 0, "repeat_share": 0.0, "top_product_types": [], "top_colours": [],
             "days_since_last_purchase": None, "bought_articles": []}
        )
        return profile
    attrs = articles.reindex(rows["article_id"].astype("int64").to_numpy())
    n_distinct = int(rows["article_id"].nunique())
    last = pd.to_datetime(rows["t_dat"]).max().normalize()
    profile.update(
        {
            "n_distinct_articles": n_distinct,
            "repeat_share": round((len(rows) - n_distinct) / len(rows), 3),
            "top_product_types": _top(attrs["product_type_name"].fillna("Unknown"), 3),
            "top_colours": _top(attrs["colour_group_name"].fillna("Unknown"), 2),
            "days_since_last_purchase": int((pd.Timestamp(train_end).normalize() - last).days),
            "bought_articles": sorted(int(a) for a in rows["article_id"].unique()),
        }
    )
    return profile


def profile_line(profile: Mapping[str, Any]) -> str:
    """One readable line for the report (no ids)."""
    if profile["n_purchases"] == 0:
        return f"{profile['label']}: no purchase in the fit window."
    types = ", ".join(f"{t['value']} {round(100 * t['share'])}%" for t in profile["top_product_types"])
    colours = ", ".join(f"{c['value']} {round(100 * c['share'])}%" for c in profile["top_colours"])
    return (
        f"{profile['label']}: {profile['n_purchases']} purchases "
        f"({profile['n_distinct_articles']} distinct articles); {types}; {colours}."
    )


def profile_brief(profile: Mapping[str, Any]) -> str:
    """Short form for a table note: purchases and the share the template selects on."""
    name = profile.get("short", profile["label"])
    if profile["n_purchases"] == 0:
        return f"{name}: no purchase"
    if profile.get("rule") == "repeat":
        return f"{name}: {profile['n_purchases']} purchases, {round(100 * profile['repeat_share'])}% repeats"
    top = profile["top_product_types"][0]
    return f"{name}: {profile['n_purchases']} purchases, {round(100 * top['share'])}% {top['value'].lower()}"


# ----------------------------------------------------------------------------- table


def _article_label(articles: pd.DataFrame, article_id: Any) -> str:
    key = int(article_id)
    if key not in articles.index:
        return "Unknown article"
    row = articles.loc[key]
    return f"{row['product_type_name']}, {row['colour_group_name']}"


def build_table(
    candidates: Mapping[str, Any],
    cascade: Mapping[str, Any],
    profiles: Mapping[str, Mapping[str, Any]],
    articles: pd.DataFrame,
    *,
    k: int = 10,
    cold_rule: str = "switch",
) -> dict[str, Any]:
    """Columns: visual order, then one column per profile role found in the cascade.

    ``cold_rule="switch"`` (default) shows the visual order for a shopper with no
    fit-window purchase, the rule the report states for the cascade.
    ``cold_rule="model"`` shows what ``hybrid_demo.py`` ranked for that shopper
    (its popularity fallback).
    """
    if cold_rule not in {"switch", "model"}:
        raise ValueError("cold_rule must be 'switch' or 'model'")
    if cascade.get("schema") != "personal_cascade/v1":
        raise ValueError("cascade must be a personal_cascade/v1 file from scripts/hybrid_demo.py")
    visual: list[int] = []
    for row in sorted(candidates["candidates"], key=lambda r: r.get("rank", 0)):
        article_id = int(row["article_id"])
        if article_id not in visual:
            visual.append(article_id)
    columns = [{"role": "visual", "label": "Visual only", "items": visual[:k], "bought": set()}]
    merged_cold: list[str] = []
    missing = []
    for role, profile in profiles.items():
        result = cascade["users"].get(role)
        if result is None:
            missing.append(role)
            continue
        cold = not result.get("has_fit_history", True) or result.get("user_id") == COLD_ID
        if cold and cold_rule == "switch":
            merged_cold.append(role)   # same list as the visual column: one column, not two
            continue
        items = [int(row["article_id"]) for row in result["shown"]][:k]
        columns.append(
            {"role": role, "label": profile.get("short", profile["label"]), "items": items,
             "bought": set(int(a) for a in profile.get("bought_articles", []))}
        )
    if merged_cold:
        names = " / ".join(profiles[role].get("short", profiles[role]["label"]) for role in merged_cold)
        columns[0]["label"] = f"Visual only = {names}"
    rows = []
    for rank in range(1, k + 1):
        cells = []
        for column in columns:
            if rank > len(column["items"]):
                cells.append("")
                continue
            article_id = column["items"][rank - 1]
            mark = " *" if article_id in column["bought"] else ""
            cells.append(_article_label(articles, article_id) + mark)
        rows.append({"rank": rank, "cells": cells})
    return {
        "schema": "demo_scenarios_table/v1",
        "note": NOTE,
        "model": cascade.get("model"),
        "mode": cascade.get("mode"),
        "k": k,
        "cold_rule": cold_rule,
        "headers": ["Rank", *(column["label"] for column in columns)],
        "rows": rows,
        "profiles": [profile_line(profiles[role]) for role in merged_cold]
        + [profile_line(profiles[c["role"]]) for c in columns[1:]],
        "profiles_brief": [profile_brief(profiles[c["role"]]) for c in columns[1:]],
        "marker": "* = the shopper bought this article in the fit window",
        "missing_roles": missing,
    }


def write_table(table: Mapping[str, Any], out_prefix: str | Path) -> list[Path]:
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    headers = table["headers"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in table["rows"]:
        lines.append("| " + " | ".join([str(row["rank"]), *row["cells"]]) + " |")
    cold = ("a shopper with no fit-window purchase gets the visual order" if table["cold_rule"] == "switch"
            else "a shopper with no fit-window purchase gets the model's popularity fallback")
    caption = (
        f"Illustration of the demonstration cascade (personal score: {table['model']}, {table['mode']}; "
        f"{cold}); not an evaluated result."
    )
    md = [caption, "", *lines, "", table["marker"], "", *(f"- {line}" for line in table["profiles"])]
    paths = [prefix.with_suffix(".md"), prefix.with_suffix(".csv"), prefix.with_suffix(".json")]
    paths[0].write_text("\n".join(md) + "\n", encoding="utf-8")
    with paths[1].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in table["rows"]:
            writer.writerow([row["rank"], *row["cells"]])
    paths[2].write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    return paths


# ----------------------------------------------------------------------------- cli


def _cmd_select(args: argparse.Namespace) -> None:
    from src.config import load_config
    from src.data.split import load_split_config
    from src.data.transactions import load_transactions

    cfg = load_config(args.config)
    split_cfg = load_split_config(cfg["paths"]["split_config_file"])
    data = Path(args.data)
    templates = load_templates(args.templates)
    articles = load_articles(data / "articles.csv")
    print("Reading fit-window purchases (validation and test rows are dropped while reading)...")
    frame = load_transactions(data / "transactions_train.csv", exclude_from=split_cfg["val_start"],
                              chunksize=args.chunksize)
    users, profiles, unmatched = select_users(frame, articles, templates, train_end=split_cfg["train_end"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scenario_users.json").write_text(json.dumps(users, indent=2) + "\n", encoding="utf-8")
    (out / "scenario_profiles.json").write_text(
        json.dumps({"note": NOTE, "train_end": split_cfg["train_end"], "profiles": profiles}, indent=2) + "\n",
        encoding="utf-8",
    )
    for role, profile in profiles.items():
        print(" ", role, "->", profile_line(profile))
    if unmatched:
        print("No customer matched:", ", ".join(unmatched), "(loosen min_share or min_purchases)")
    print(f"written: {out / 'scenario_users.json'} (local only, holds customer ids)")
    print(f"written: {out / 'scenario_profiles.json'}")


def _cmd_table(args: argparse.Namespace) -> None:
    candidates = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    cascade = json.loads(Path(args.cascade).read_text(encoding="utf-8"))
    profiles_payload = json.loads(Path(args.profiles).read_text(encoding="utf-8"))
    profiles = profiles_payload.get("profiles", profiles_payload)
    table = build_table(candidates, cascade, profiles, load_articles(args.articles), k=args.k,
                        cold_rule=args.cold_rule)
    for path in write_table(table, args.out):
        print(f"written: {path}")
    if table["missing_roles"]:
        print("Not in the cascade file:", ", ".join(table["missing_roles"]))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sel = sub.add_parser("select", help="pick one user per template (fit window only)")
    sel.add_argument("--data", required=True, help="folder with transactions_train.csv and articles.csv")
    sel.add_argument("--templates", default="configs/demo_scenarios.json")
    sel.add_argument("--config", default="configs/default.yaml")
    sel.add_argument("--out-dir", default="outputs/scenarios")
    sel.add_argument("--chunksize", type=int, default=1_000_000)
    sel.set_defaults(func=_cmd_select)

    tab = sub.add_parser("table", help="report table from hybrid_demo output")
    tab.add_argument("--candidates", required=True, help="photo_to_candidates JSON")
    tab.add_argument("--cascade", required=True, help="personal_cascade/v1 JSON from scripts/hybrid_demo.py")
    tab.add_argument("--profiles", required=True, help="scenario_profiles.json from the select step")
    tab.add_argument("--articles", required=True, help="articles.csv")
    tab.add_argument("--k", type=int, default=10)
    tab.add_argument("--cold-rule", choices=["switch", "model"], default="switch",
                     help="switch: visual order for a shopper with no fit-window purchase (report rule); "
                          "model: the ranking hybrid_demo.py wrote")
    tab.add_argument("--out", default="outputs/scenarios/table")
    tab.set_defaults(func=_cmd_table)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
