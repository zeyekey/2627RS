"""Share of repeat purchases quoted in the RQ2 discussion (V-A), from the train and validation weeks only.

    python scripts/rq2_purchase_shares.py      # writes reports/rq2_purchase_shares.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.cache_validation_frames import load  # noqa: E402


def shares(train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    def key(frame):
        return frame["customer_id"].cat.codes.to_numpy(np.int64) * 10**10 + frame["article_id"].to_numpy(np.int64)
    pairs = np.unique(key(validation))
    return {
        "validation_pairs": int(len(pairs)),
        "validation_pairs_repeating_a_train_pair": float(np.isin(pairs, key(train)).mean()),
    }


if __name__ == "__main__":
    result = shares(*load())
    (_ROOT / "reports" / "rq2_purchase_shares.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)
