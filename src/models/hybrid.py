"""Personal scores on a visual candidate list.

The demo cascade is not an offline metric. It sorts a photo's candidates by the
personal score, keeps 12, and returns the remaining visual order beside that list.
Cold users, who have no fit-window purchase, keep the visual order
(``scripts/hybrid_demo.py`` passes the visual rank as their score).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd


def format_article_id(article_id: Any) -> str:
    """H&M article ids are 10 digits with leading zeros."""
    return f"{int(article_id):010d}"


def cascade_rerank(
    candidates: Sequence[Mapping[str, Any]],
    personal_scores: Sequence[float],
    *,
    k: int = 12,
) -> dict[str, Any]:
    """Sort candidates by personal score and keep the visual order as a side list.

    Duplicate article ids keep the first row (the better visual rank). Ties in
    the personal score break toward the smaller article id.
    """
    if len(candidates) != len(personal_scores):
        raise ValueError("personal_scores must align with candidates")
    if k < 1:
        raise ValueError("k must be at least 1")

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate, score in zip(candidates, personal_scores):
        article_id = format_article_id(candidate["article_id"])
        if article_id in seen:
            continue
        seen.add(article_id)
        rows.append(
            {
                "article_id": article_id,
                "visual_score": candidate.get("visual_score"),
                "visual_rank": candidate.get("rank"),
                "personal_score": float(score),
            }
        )

    ranked = sorted(rows, key=lambda row: (-row["personal_score"], row["article_id"]))
    shown = []
    for rank, row in enumerate(ranked[:k], start=1):
        shown.append({"rank": rank, **row})
    shown_ids = {row["article_id"] for row in shown}
    visual_side = [
        {
            "visual_rank": row["visual_rank"],
            "article_id": row["article_id"],
            "visual_score": row["visual_score"],
        }
        for row in rows
        if row["article_id"] not in shown_ids
    ]
    return {"k": k, "shown": shown, "visual_side": visual_side}


def _min_max(values: Sequence[float]) -> list[float]:
    low, high = min(values), max(values)
    if high == low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def weighted_rerank(
    candidates: Sequence[Mapping[str, Any]],
    personal_scores: Sequence[float],
    *,
    k: int = 12,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Rank by ``alpha * visual + (1 - alpha) * personal``, both min-max scaled.

    Scaling runs over the photo's deduplicated candidate list, so the weight means
    the same thing for every shopper. ``alpha = 0`` gives the cascade order and
    ``alpha = 1`` the visual order. Demo only; not an offline metric. Ties break
    toward the smaller article id.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if len(candidates) != len(personal_scores):
        raise ValueError("personal_scores must align with candidates")
    if k < 1:
        raise ValueError("k must be at least 1")

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate, score in zip(candidates, personal_scores):
        article_id = format_article_id(candidate["article_id"])
        if article_id in seen:
            continue
        seen.add(article_id)
        visual = candidate.get("visual_score")
        rows.append(
            {
                "article_id": article_id,
                "visual_score": visual,
                "visual_rank": candidate.get("rank"),
                "personal_score": float(score),
            }
        )
    if not rows:
        return {"k": k, "alpha": alpha, "shown": [], "visual_side": []}
    visual_scores = [
        float(row["visual_score"]) if row["visual_score"] is not None else 0.0 for row in rows
    ]
    visual_norm = _min_max(visual_scores)
    personal_norm = _min_max([row["personal_score"] for row in rows])
    for row, vis, per in zip(rows, visual_norm, personal_norm):
        row["combined_score"] = alpha * vis + (1.0 - alpha) * per

    ranked = sorted(rows, key=lambda row: (-row["combined_score"], row["article_id"]))
    shown = [{"rank": rank, **row} for rank, row in enumerate(ranked[:k], start=1)]
    shown_ids = {row["article_id"] for row in shown}
    visual_side = [
        {
            "visual_rank": row["visual_rank"],
            "article_id": row["article_id"],
            "visual_score": row["visual_score"],
        }
        for row in rows
        if row["article_id"] not in shown_ids
    ]
    return {"k": k, "alpha": alpha, "shown": shown, "visual_side": visual_side}


def select_demo_users(train: pd.DataFrame, validation: pd.DataFrame) -> dict[str, str]:
    """One cold user, one warm user, and one user who repeats a train purchase.

    Ids come from the validation week only. Selection is the smallest id in
    each group so the choice does not depend on row order.
    """
    if train.empty or validation.empty:
        return {}
    train_items = train.groupby("customer_id", observed=True)["article_id"].agg(
        lambda values: {int(item) for item in values}
    )
    val_items = validation.groupby("customer_id", observed=True)["article_id"].agg(
        lambda values: {int(item) for item in values}
    )
    train_users = set(train_items.index)
    cold = sorted((str(user) for user in val_items.index if user not in train_users))
    repurchase: list[str] = []
    warm: list[str] = []
    for user, items in val_items.items():
        if user not in train_users:
            continue
        label = str(user)
        if items & train_items[user]:
            repurchase.append(label)
        else:
            warm.append(label)
    repurchase.sort()
    warm.sort()
    chosen: dict[str, str] = {}
    if cold:
        chosen["cold_user"] = cold[0]
    if warm:
        chosen["warm_user"] = warm[0]
    if repurchase:
        chosen["repurchase_user"] = repurchase[0]
    return chosen
