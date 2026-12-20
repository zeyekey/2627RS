"""Score one photo-to-candidates file with a fitted personal model.

The validation path drops the reserved test week. Popularity and repurchase refit
from that frame. ALS, BPR and VBPR do too; VBPR also needs ``--vectors``.

``--light`` (popularity / repurchase only) reads just the demo users' history and
the last 30 days of train, which gives the same scores for those users without
holding the 31M-row frame. ``--params-from`` takes the tuned settings from
``baseline_results.json``.

Demo only. Not an offline metric.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_config
from src.data.split import load_split_config
from src.data.transactions import load_demo_frame, load_validation_frames
from src.models import MODEL_REGISTRY
from src.models.hybrid import cascade_rerank, weighted_rerank
from src.models.visual import load_visual_features


def _tuned_params(path: str | None, model: str) -> dict:
    if not path:
        return {}
    results = json.loads(Path(path).read_text(encoding="utf-8"))
    record = results.get("models", {}).get(model)
    if not record:
        raise SystemExit(f"{path} has no tuned parameters for {model!r}")
    return dict(record["best_params"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--candidates", required=True, help="photo_to_candidates JSON")
    parser.add_argument("--user", default=None, help="one customer_id")
    parser.add_argument("--demo-users", default=None, help="demo_users.json (cold / warm / repurchase)")
    parser.add_argument("--model", default="repurchase")
    parser.add_argument("--params-from", default=None, help="baseline_results.json for tuned settings")
    parser.add_argument("--vectors", default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument("--light", action="store_true", help="popularity / repurchase only; small frame")
    parser.add_argument(
        "--mode",
        choices=["cascade", "weighted"],
        default="cascade",
        help="cascade: sort the visual top list by personal score; weighted: alpha*visual + (1-alpha)*personal",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="visual weight for --mode weighted")
    args = parser.parse_args()

    if args.model not in MODEL_REGISTRY:
        raise SystemExit(f"unknown model {args.model!r}")
    if args.light and args.model not in {"popularity", "repurchase"}:
        raise SystemExit("--light is only valid for popularity and repurchase")
    if not args.user and not args.demo_users:
        raise SystemExit("give --user or --demo-users")

    users: dict[str, str] = {}
    if args.demo_users:
        users.update(json.loads(Path(args.demo_users).read_text(encoding="utf-8")))
    if args.user:
        users["user"] = args.user

    visual = load_visual_features(args.vectors) if args.vectors else None
    if args.model == "vbpr" and visual is None:
        raise SystemExit("vbpr requires --vectors")

    cfg = load_config(args.config)
    split_cfg = load_split_config(cfg["paths"]["split_config_file"])
    csv_path = Path(args.data) / "transactions_train.csv"
    if args.light:
        train = load_demo_frame(csv_path, split_cfg, list(users.values()))
    else:
        train, _validation, _test = load_validation_frames(csv_path, split_cfg, final=False)

    params = _tuned_params(args.params_from, args.model)
    if args.model in {"als", "bpr", "vbpr"}:
        params["random_state"] = int(cfg.get("seed", 42))
    model = MODEL_REGISTRY[args.model](**params)
    if args.model == "vbpr":
        model.set_visual(visual)
    model.fit(train)

    payload = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    candidates = payload["candidates"]
    article_ids = [row["article_id"] for row in candidates]
    train_users = set(train["customer_id"].astype(str).unique())

    results = {}
    for role, user_id in users.items():
        if user_id in train_users:
            scores = model.score([user_id], article_ids)[user_id]
        else:
            # Switching hybrid: a user with no fit-window purchase keeps the visual order.
            scores = [-float(rank) for rank in range(len(article_ids))]
        if args.mode == "weighted":
            cascade = weighted_rerank(candidates, scores, k=args.k, alpha=args.alpha)
        else:
            cascade = cascade_rerank(candidates, scores, k=args.k)
        results[role] = {
            "user_id": user_id,
            "has_fit_history": user_id in train_users,
            **cascade,
        }

    result = {
        "schema": "personal_cascade/v1",
        "model": args.model,
        "mode": args.mode,
        "alpha": args.alpha if args.mode == "weighted" else None,
        "model_params": params,
        "light_frame": bool(args.light),
        "cold_user_rule": split_cfg.get("cold_user_rule"),
        "note": "Demo only. Not an offline metric. Cold users keep the visual order (switching hybrid).",
        "source_schema": payload.get("schema"),
        "source_note": payload.get("note"),
        "users": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
