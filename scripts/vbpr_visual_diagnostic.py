"""How large is VBPR's learned visual score next to its collaborative score?

Fits the selected VBPR once (seed 42, full train window, validation-only load)
and, for a sample of validation users, compares the spread over items of the
collaborative part gamma_u . gamma_i with that of the visual part
theta_u . (E v_i), and counts how often dropping the visual part changes the
top-20 list. Writes ``outputs/rq2_ablation/vbpr_visual_diagnostic.json``.
Run it after the ablation campaign (one more VBPR fit, about one hour).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
_ROOT = Path(__file__).resolve().parents[1]
for _deps in (_ROOT / ".pydeps", _ROOT / ".pydeps-cu"):
    if _deps.is_dir():
        sys.path.insert(0, str(_deps))
sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data.split import load_split_config  # noqa: E402
from src.data.transactions import load_validation_frames  # noqa: E402
from src.eval.ranking import truth_by_user  # noqa: E402
from src.models import MODEL_REGISTRY  # noqa: E402
from src.models.visual import load_visual_features  # noqa: E402


def main() -> None:
    params = json.loads((_ROOT / "outputs/rq2_validation/baseline_results.json").read_text(encoding="utf-8"))[
        "models"]["vbpr"]["best_params"]
    cfg = load_config(str(_ROOT / "configs/default.yaml"))
    split_cfg = load_split_config(cfg["paths"]["split_config_file"])
    train, validation, _ = load_validation_frames(_ROOT / "data" / "transactions_train.csv", split_cfg)
    users = sorted((u for u, items in truth_by_user(validation).items() if items), key=str)
    model = MODEL_REGISTRY["vbpr"](**params, random_state=42)
    model.set_visual(load_visual_features(str(_ROOT / "data/hm_vectors/hm_vectors")))
    model.fit(train)
    pack = model._gpu_pack
    assert pack is not None, "GPU pack missing; run on the CUDA environment"
    torch = pack["torch"]
    known = [model._user_to_idx[u] for u in users if u in model._user_to_idx]
    rng = np.random.default_rng(42)
    sample = torch.tensor(rng.choice(known, size=min(4000, len(known)), replace=False), device=pack["user_factors"].device)
    visual_items = pack["features"] @ pack["projection"].T
    collab = pack["user_factors"][sample] @ pack["item_factors"].T
    visual = pack["user_visual"][sample] @ visual_items.T
    total = collab + visual
    top_all = torch.topk(total, 20, dim=1).indices
    top_collab = torch.topk(collab, 20, dim=1).indices
    same = (top_all == top_collab).all(dim=1).float().mean().item()
    result = {
        "n_users": int(sample.numel()),
        "std_over_items_collaborative_mean": float(collab.std(dim=1).mean()),
        "std_over_items_visual_mean": float(visual.std(dim=1).mean()),
        "ratio_visual_to_collaborative_std": float(visual.std(dim=1).mean() / collab.std(dim=1).mean()),
        "norm_user_factors_mean": float(pack["user_factors"].norm(dim=1).mean()),
        "norm_user_visual_mean": float(pack["user_visual"].norm(dim=1).mean()),
        "norm_projection": float(pack["projection"].norm()),
        "top20_identical_without_visual_share": same,
    }
    out = _ROOT / "outputs/rq2_ablation/vbpr_visual_diagnostic.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
