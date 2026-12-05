"""Equal-budget hyperparameter grids for baseline models.

Tuning must use the validation week only. Neighbourhood / count statistics for
cold-start thresholds come from train (or train+val on a --final fit), never test.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

# Shared trial budget: each model may consume at most this many configs.
DEFAULT_TRIAL_BUDGET = 20


def _take(budget: int, configs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if budget < 1:
        raise ValueError("trial budget must be >= 1")
    return list(configs[:budget])


def popularity_param_grid(budget: int = DEFAULT_TRIAL_BUDGET) -> list[dict[str, Any]]:
    """Window lengths (days) for the popularity baseline."""
    windows = [7, 3, 14, 1, 28, 5, 10, 21, 2, 4, 6, 8, 9, 12, 15, 18, 30, 45, 60, 90]
    return _take(budget, [{"window_days": w} for w in windows])


def repurchase_param_grid(budget: int = DEFAULT_TRIAL_BUDGET) -> list[dict[str, Any]]:
    """Repurchase uses the same popularity padding windows."""
    return popularity_param_grid(budget)


def als_param_grid(budget: int = DEFAULT_TRIAL_BUDGET) -> list[dict[str, Any]]:
    """Deterministic ALS grid (same size budget as other models)."""
    factors = [32, 64, 128]
    regularizations = [0.01, 0.1, 1.0]
    iterations = [10, 15, 20]
    alphas = [20.0, 40.0]
    configs: list[dict[str, Any]] = []
    for f in factors:
        for reg in regularizations:
            for it in iterations:
                for alpha in alphas:
                    configs.append(
                        {
                            "factors": f,
                            "regularization": reg,
                            "iterations": it,
                            "alpha": alpha,
                        }
                    )
    return _take(budget, configs)


def bpr_param_grid(budget: int = DEFAULT_TRIAL_BUDGET) -> list[dict[str, Any]]:
    """Deterministic BPR grid with the same trial budget as ALS."""
    factors = [32, 64, 128]
    regularizations = [0.01, 0.1, 0.001]
    iterations = [50, 100, 150]
    # alpha unused by BPR but kept so constructors share a kwargs shape
    configs: list[dict[str, Any]] = []
    for f in factors:
        for reg in regularizations:
            for it in iterations:
                configs.append(
                    {
                        "factors": f,
                        "regularization": reg,
                        "iterations": it,
                        "alpha": 1.0,
                    }
                )
    return _take(budget, configs)


PARAM_GRIDS = {
    "popularity": popularity_param_grid,
    "repurchase": repurchase_param_grid,
    "als": als_param_grid,
    "bpr": bpr_param_grid,
}


def iter_trials(model_name: str, budget: int = DEFAULT_TRIAL_BUDGET) -> Iterator[dict[str, Any]]:
    if model_name not in PARAM_GRIDS:
        raise KeyError(f"no param grid for model {model_name!r}")
    yield from PARAM_GRIDS[model_name](budget)


def merge_params(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    merged.update(override)
    return merged
