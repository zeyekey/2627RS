"""Describe the DeepFashion Consumer-to-Shop splits used for RQ1 (no images needed).

Reads only the annotation files and writes a JSON summary plus a run log. The images
and the zip password are not needed and must never be committed.

    python scripts/deepfashion_split_stats.py --data data/deepfashion --out outputs/deepfashion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.deepfashion import bbox_statistics, load_bboxes, load_eval_partition, split_statistics
from src.eval.runlog import write_run_log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="folder that contains Eval/ and Anno/")
    ap.add_argument("--out", default="outputs/deepfashion")
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = load_eval_partition(data_dir / "Eval" / "list_eval_partition.txt")
    summary = split_statistics(pairs)
    bbox_path = data_dir / "Anno" / "list_bbox_consumer2shop.txt"
    if bbox_path.exists():
        summary["bboxes"] = bbox_statistics(load_bboxes(bbox_path))

    text = json.dumps(summary, indent=2)
    print(text)
    (out_dir / "deepfashion_split_stats.json").write_text(text + "\n", encoding="utf-8")
    write_run_log(
        out_dir / "runs" / "deepfashion_split_stats.json",
        config={"data": str(data_dir), "out": str(out_dir)},
        seed=0,
        metrics={"test_queries": summary["splits"]["test"]["consumer_images"],
                 "test_gallery": summary["splits"]["test"]["shop_images"]},
        cwd=_ROOT,
    )
    print(f"written: {out_dir / 'deepfashion_split_stats.json'}")


if __name__ == "__main__":
    main()
