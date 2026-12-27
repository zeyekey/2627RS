"""Shared scoring for the v1.1 RQ2 runs: all purchases, and only articles new to the customer.

"New" means the customer did not buy the article in the fit window. In that view every
model's list has the customer's earlier purchases removed before the cut at K, and the
relevant set is the validation-week purchases that are new to the customer.
"""

from __future__ import annotations

import numpy as np

KS = (10, 12, 20)


class Judge:
    def __init__(self, train, validation, catalogue_size: int = 105542):
        self.catalogue_size = catalogue_size
        truth = validation.groupby("customer_id", observed=True)["article_id"].agg(lambda s: set(map(int, s)))
        self.truth = {str(u): items for u, items in truth.items() if items}
        self.users = sorted(self.truth)
        cats = train["customer_id"].cat.categories
        wanted = set(self.users)
        flag = np.fromiter((c in wanted for c in cats), dtype=bool, count=len(cats))
        sub = train.loc[flag[train["customer_id"].cat.codes.to_numpy()]]
        hist = sub.assign(customer_id=sub["customer_id"].cat.remove_unused_categories()).groupby(
            "customer_id", observed=True)["article_id"].agg(lambda s: set(map(int, s)))
        self.history = {str(u): items for u, items in hist.items()}
        self.seen_items = set(map(int, train["article_id"].unique()))
        self.new_truth = {u: self.truth[u] - self.history.get(u, set()) for u in self.users}
        self.cold_user = np.array([u not in self.history for u in self.users])
        self.has_new = np.array([bool(self.new_truth[u]) for u in self.users])

    def per_user(self, recs: dict, truth: dict) -> dict[str, np.ndarray]:
        out = {f"{m}{k}": np.zeros(len(self.users), np.float32) for m in ("ap", "r") for k in KS}
        for row, user in enumerate(self.users):
            relevant = truth[user]
            if not relevant:
                continue
            hits = np.fromiter((int(i) in relevant for i in recs[user][:20]), dtype=bool)
            for k in KS:
                h = hits[:k]
                if h.any():
                    pos = np.flatnonzero(h)
                    out[f"ap{k}"][row] = (np.arange(1, len(pos) + 1) / (pos + 1)).sum() / min(len(relevant), k)
                    out[f"r{k}"][row] = len(pos) / len(relevant)
        return out

    def summary(self, recs: dict, arrays: dict, mask: np.ndarray, truth: dict) -> dict[str, float]:
        out = {f"map@{k}": float(arrays[f"ap{k}"][mask].mean()) for k in KS}
        out |= {f"recall@{k}": float(arrays[f"r{k}"][mask].mean()) for k in KS}
        shown = np.concatenate([np.asarray(recs[u][:12], np.int64) for u, m in zip(self.users, mask) if m])
        out["coverage@12"] = float(len(np.unique(shown)) / self.catalogue_size)
        cold_truth = {u: {i for i in truth[u] if i not in self.seen_items} for u in self.users}
        cold = np.array([bool(cold_truth[u]) for u in self.users])
        cold_arrays = self.per_user(recs, cold_truth)
        out["map@12_cold_item"] = float(cold_arrays["ap12"][cold].mean()) if cold.any() else 0.0
        out["recall@20_cold_item"] = float(cold_arrays["r20"][cold].mean()) if cold.any() else 0.0
        out["n_users"] = int(mask.sum())
        return out


def top_new(recs: list, history: set, k: int = 20) -> list:
    return [i for i in recs if int(i) not in history][:k]


def vbpr_lists(model, users: list, history: dict, k: int = 20, batch: int = 512) -> tuple[dict, dict]:
    """Top-``k`` lists of a VBPR fit that is on the GPU: (all articles, earlier purchases removed).

    Same lists as ``model.recommend`` without and with ``exclude=history``, in one pass.
    Customers without fit-window purchases get the popularity fallback, as in ``recommend``.
    """
    pack = model._gpu_pack
    torch = pack["torch"]
    device = pack["user_factors"].device
    fallback = [int(i) for i in model._popularity._top[:k]]
    everything = {u: fallback for u in users if u not in model._user_to_idx}
    fresh = {u: top_new(model._popularity._top, history.get(u, set()), k) for u in everything}
    known = [u for u in users if u in model._user_to_idx]
    ids = np.asarray(model._idx_to_item, dtype=np.int64)
    visual_items = pack["features"] @ pack["projection"].T
    for start in range(0, len(known), batch):
        part = known[start:start + batch]
        index = torch.tensor([model._user_to_idx[u] for u in part], device=device)
        scores = pack["user_factors"][index] @ pack["item_factors"].T
        scores += pack["user_visual"][index] @ visual_items.T
        top = ids[torch.topk(scores, k, dim=1).indices.cpu().numpy()]
        rows, cols = [], []
        for row, u in enumerate(part):
            mine = [model._item_to_idx[i] for i in history.get(u, ()) if i in model._item_to_idx]
            rows += [row] * len(mine)
            cols += mine
        if cols:
            scores[torch.tensor(rows, device=device), torch.tensor(cols, device=device)] = float("-inf")
        new = ids[torch.topk(scores, k, dim=1).indices.cpu().numpy()]
        for row, u in enumerate(part):
            everything[u] = top[row].tolist()
            fresh[u] = new[row].tolist()
        del scores
    return everything, fresh


def visual_share(model, n: int = 256) -> float:
    """Spread over articles of the visual score divided by that of the collaborative score."""
    pack = model._gpu_pack
    items = pack["features"] @ pack["projection"].T
    visual = (pack["user_visual"][:n] @ items.T).std(dim=1).mean()
    collaborative = (pack["user_factors"][:n] @ pack["item_factors"].T).std(dim=1).mean()
    return float(visual / collaborative)
