"""Cache the validation-only frames as arrays so repeated RQ2 fits load in seconds.

Reads through ``load_validation_frames(final=False)``: the reserved test week is dropped
while the CSV is read and never reaches the cache. The cache holds customer ids, so it
stays under ``outputs/`` (ignored by git).
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data.split import load_split_config  # noqa: E402
from src.data.transactions import load_validation_frames  # noqa: E402

CACHE = _ROOT / "outputs" / "rq2_v11" / "cache"


def build(cache: Path = CACHE, data: Path | None = None) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(_ROOT / "configs/default.yaml"))
    split_cfg = load_split_config(cfg["paths"]["split_config_file"])
    train, validation, _ = load_validation_frames((data or _ROOT / "data") / "transactions_train.csv", split_cfg)
    for name, frame in (("train", train), ("validation", validation)):
        np.save(cache / f"{name}_codes.npy", frame["customer_id"].cat.codes.to_numpy(np.int32))
        np.save(cache / f"{name}_articles.npy", frame["article_id"].to_numpy(np.int32))
        np.save(cache / f"{name}_dates.npy", frame["t_dat"].to_numpy("datetime64[D]"))
        (cache / f"{name}_customers.txt").write_text(
            "\n".join(map(str, frame["customer_id"].cat.categories)), encoding="utf-8")
        print(name, len(frame), frame["t_dat"].min(), frame["t_dat"].max(), flush=True)


def load(cache: Path = CACHE, data: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not (cache / "validation_customers.txt").exists():
        build(cache, data)
    frames = []
    for name in ("train", "validation"):
        categories = (cache / f"{name}_customers.txt").read_text(encoding="utf-8").split("\n")
        frames.append(pd.DataFrame({
            "t_dat": np.load(cache / f"{name}_dates.npy").astype("datetime64[ns]"),
            "customer_id": pd.Categorical.from_codes(np.load(cache / f"{name}_codes.npy"), categories=categories),
            "article_id": np.load(cache / f"{name}_articles.npy"),
        }))
    return frames[0], frames[1]


if __name__ == "__main__":
    build()
