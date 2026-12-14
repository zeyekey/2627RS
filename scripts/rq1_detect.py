"""Run Grounding DINO on the RQ1 test images and save garment boxes (no retrieval here).

Settings come from ``configs/rq1_detector.json`` (fixed before the run). Output:
``<out>/detections/<side>_boxes.csv`` with one row per kept box (``box_rank`` 0 = best)
or one ``fallback=1`` row with the full image when nothing passes the threshold, and
``<out>/detections/<side>_summary.json`` (coverage, boxes per image, overlap of the best
box with the ground-truth box, time, versions).

The CSV is appended as it goes, so a stopped run continues where it stopped.
No Recall@K is computed here, so a trial run cannot steer any setting.

    python scripts/rq1_detect.py --data data/deepfashion --side queries --limit 200   # trial
    python scripts/rq1_detect.py --data data/deepfashion --side both
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.deepfashion import load_bboxes, load_eval_partition
from src.retrieval.deepfashion_rq1 import BOX_COLUMNS, build_test_tables
from src.retrieval.detect import box_iou, load_detector_config, read_boxes

FIELDS = ["image_name", "box_rank", *BOX_COLUMNS, "score", "label", "fallback"]


def _done_names(path: Path) -> set[str]:
    if not path.exists():
        return set()
    rows = pd.read_csv(path, on_bad_lines="skip").dropna(subset=["image_name", "x_2"])
    return set(rows["image_name"])


def run_side(side: str, table: pd.DataFrame, data_dir: Path, det_dir: Path, config: dict, batch_size: int,
             fp16: bool = False) -> Path:
    from PIL import Image

    from src.retrieval.detect import GroundingDinoDetector

    csv_path = det_dir / f"{side}_boxes.csv"
    done = _done_names(csv_path)
    todo = [n for n in table["image_name"] if n not in done]
    print(f"[{side}] {len(table)} images, {len(done)} already done, {len(todo)} to go", flush=True)
    if not todo:
        return csv_path

    sizes = {}
    for name in todo:
        with Image.open(data_dir / name) as img:
            sizes[name] = img.size
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for name in todo:
        buckets[sizes[name]].append(name)

    detector = GroundingDinoDetector(config, fp16=fp16)
    print(f"[{side}] {config['model_id']} on {detector.device}, fp16={detector.fp16}", flush=True)
    new_file = not csv_path.exists()
    t0, n = time.time(), 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for size, names in buckets.items():
            for start in range(0, len(names), batch_size):
                batch = names[start : start + batch_size]
                images = []
                for name in batch:
                    with Image.open(data_dir / name) as img:
                        images.append(img.convert("RGB"))
                for name, found in zip(batch, detector.detect(images)):
                    if not found:
                        writer.writerow({"image_name": name, "box_rank": 0, "x_1": 0, "y_1": 0,
                                         "x_2": size[0], "y_2": size[1], "score": 0.0, "label": -1, "fallback": 1})
                    for rank, box in enumerate(found):
                        writer.writerow({"image_name": name, "box_rank": rank, **box, "fallback": 0})
                fh.flush()
                n += len(batch)
                if n % 500 < batch_size:
                    rate = n / max(time.time() - t0, 1e-9)
                    print(f"  [{side}] {n}/{len(todo)}  {rate:.1f} img/s  ~{(len(todo) - n) / rate / 60:.0f} min left", flush=True)
    print(f"[{side}] done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return csv_path


def summarise(side: str, table: pd.DataFrame, csv_path: Path, config: dict, seconds: float, limit: int | None) -> dict:
    det = read_boxes(csv_path)
    det = det[det["image_name"].isin(set(table["image_name"]))]
    per_image = det.groupby("image_name")
    fallback = per_image["fallback"].max()
    n_boxes = per_image.size().where(fallback == 0, 0)
    best = det[det["box_rank"] == 0].set_index("image_name")
    gt = table.set_index("image_name")[BOX_COLUMNS]
    ious = np.array([
        box_iou(best.loc[name, BOX_COLUMNS].to_numpy(float), gt.loc[name].to_numpy(float))
        for name in best.index if name in gt.index
    ])
    any_iou = det.merge(gt.add_suffix("_gt"), left_on="image_name", right_index=True, how="left")
    any_hit = any_iou.assign(iou=[
        box_iou(r[BOX_COLUMNS].to_numpy(float), r[[c + "_gt" for c in BOX_COLUMNS]].to_numpy(float))
        for _, r in any_iou.iterrows()
    ]).groupby("image_name")["iou"].max()
    categories = [c.strip() for c in config["prompt"].split(".") if c.strip()]
    labels = det[(det["fallback"] == 0) & (det["box_rank"] == 0)]["label"].value_counts()
    return {
        "side": side,
        "n_images": int(per_image.ngroups),
        "trial_limit": limit,
        "share_with_box": round(float(1 - fallback.mean()), 4),
        "boxes_per_image_mean": round(float(n_boxes.mean()), 3),
        "boxes_per_image_counts": {str(k): int(v) for k, v in n_boxes.value_counts().sort_index().items()},
        "best_box_iou_with_gt": {
            "median": round(float(np.median(ious)), 3),
            "share_ge_0.5": round(float(np.mean(ious >= 0.5)), 4),
        },
        "any_box_iou_with_gt_ge_0.5": round(float(np.mean(any_hit.to_numpy() >= 0.5)), 4),
        "best_box_label_counts": {categories[int(k)] if 0 <= int(k) < len(categories) else str(k): int(v) for k, v in labels.items()},
        "seconds_this_run": round(seconds, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/rq1")
    ap.add_argument("--side", default="both", choices=["queries", "gallery", "both"])
    ap.add_argument("--limit", type=int, default=None, help="first N images of each side (trial)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--fp16", action="store_true", help="autocast to fp16 on the GPU (faster; check against fp32 on the trial first)")
    args = ap.parse_args()

    config = load_detector_config()
    data_dir = Path(args.data)
    pairs = load_eval_partition(data_dir / "Eval" / "list_eval_partition.txt")
    boxes = load_bboxes(data_dir / "Anno" / "list_bbox_consumer2shop.txt")
    queries, gallery = build_test_tables(pairs, boxes)
    tables = {"queries": queries, "gallery": gallery}
    sides = ["queries", "gallery"] if args.side == "both" else [args.side]

    det_dir = Path(args.out) / (("detections_trial" + ("_fp16" if args.fp16 else "")) if args.limit else "detections")
    det_dir.mkdir(parents=True, exist_ok=True)
    versions = {"python": platform.python_version()}
    for module in ("torch", "transformers", "PIL"):
        try:
            versions[module] = __import__(module).__version__
        except Exception:  # noqa: BLE001
            versions[module] = "not installed"

    for side in sides:
        table = tables[side] if args.limit is None else tables[side].iloc[: args.limit]
        t0 = time.time()
        csv_path = run_side(side, table, data_dir, det_dir, config, args.batch_size, args.fp16)
        summary = summarise(side, table, csv_path, config, time.time() - t0, args.limit)
        summary["config"] = config
        summary["precision"] = "fp16 autocast" if args.fp16 else "fp32"
        summary["versions"] = versions
        out = det_dir / f"{side}_summary.json"
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k not in ("config", "versions")}, indent=2))


if __name__ == "__main__":
    main()
