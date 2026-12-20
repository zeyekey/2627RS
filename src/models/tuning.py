"""Equal-budget hyperparameter grids for baseline models.

Tuning must use the validation week only. Neighbourhood / count statistics for
cold-start thresholds come from train (or train+val on a --final fit), never test.

P7: each model consumes the same trial budget (default 20). When the ordered grid
is larger than the budget, a seed-42 shuffle selects which 20 configs run.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

_GRID_PATH = Path(__file__).resolve().parents[2] / "configs" / "vbpr_grid.json"

# Shared trial budget: each model may consume at most this many configs.
DEFAULT_TRIAL_BUDGET = 20
TUNING_SAMPLE_SEED = 42


def _take(
    budget: int,
    configs: Sequence[dict[str, Any]],
    *,
    seed: int = TUNING_SAMPLE_SEED,
) -> list[dict[str, Any]]:
    if budget < 1:
        raise ValueError("trial budget must be >= 1")
    if budget >= len(configs):
        return list(configs)
    # Deterministic sample so every model sees the same budget with seed 42 (P7).
    chosen = list(configs)
    random.Random(seed).shuffle(chosen)
    return chosen[:budget]


def popularity_param_grid(budget: int = DEFAULT_TRIAL_BUDGET) -> list[dict[str, Any]]:
    """Window lengths (days) for the popularity baseline."""
    # Same 20 windows as report Table IV (exhaustive; order fixed for reproducibility).
    windows = list(range(1, 11)) + [12, 14, 15, 18, 21, 28, 30, 45, 60, 90]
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


def vbpr_full_grid(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Cartesian product written in ``configs/vbpr_grid.json`` before any VBPR fit."""
    grid_path = Path(path) if path is not None else _GRID_PATH
    payload = json.loads(grid_path.read_text(encoding="utf-8"))
    space = payload["space"]
    configs: list[dict[str, Any]] = []
    for factors in space["factors"]:
        for visual_rank in space["visual_rank"]:
            for lr in space["lr"]:
                for regularization in space["regularization"]:
                    for iterations in space["iterations"]:
                        configs.append(
                            {
                                "factors": int(factors),
                                "visual_rank": int(visual_rank),
                                "lr": float(lr),
                                "regularization": float(regularization),
                                "iterations": int(iterations),
                            }
                        )
    return configs


def vbpr_param_grid(budget: int = DEFAULT_TRIAL_BUDGET, path: str | Path | None = None) -> list[dict[str, Any]]:
    """Seed-42 sample of the VBPR grid, using the same sampler as the other models."""
    grid_path = Path(path) if path is not None else _GRID_PATH
    payload = json.loads(grid_path.read_text(encoding="utf-8"))
    seed = int(payload.get("sample_seed", TUNING_SAMPLE_SEED))
    return _take(budget, vbpr_full_grid(grid_path), seed=seed)


PARAM_GRIDS = {
    "popularity": popularity_param_grid,
    "repurchase": repurchase_param_grid,
    "als": als_param_grid,
    "bpr": bpr_param_grid,
    "vbpr": vbpr_param_grid,
}


def iter_trials(model_name: str, budget: int = DEFAULT_TRIAL_BUDGET) -> Iterator[dict[str, Any]]:
    if model_name not in PARAM_GRIDS:
        raise KeyError(f"no param grid for model {model_name!r}")
    yield from PARAM_GRIDS[model_name](budget)


def merge_params(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    merged.update(override)
    return merged
