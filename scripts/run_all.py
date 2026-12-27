"""One command for every number in the report (validation week only; no test-week run).

    python scripts/run_all.py --data data --vectors data/hm_vectors/hm_vectors --deepfashion data/deepfashion

Order: tests, RQ1, RQ2 (v1.0 tuning and ablations, then the v1.1 runs and tests), RQ3. A part whose data
folder is missing is skipped and named at the end. Use ``--only`` for single parts, e.g.
``--only tests rq2``. RQ2 needs an NVIDIA GPU for VBPR.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("tests", "rq1", "rq2", "rq3")


def commands(part: str, data: str, vectors: str, deepfashion: str) -> list[list[str]]:
    if part == "tests":
        return [["-m", "pytest", "-q"]]
    if part == "rq1":
        runs = [["scripts/rq1_retrieval.py", "--data", deepfashion, "--crop", "gt"],
                ["scripts/rq1_detect.py", "--data", deepfashion]]
        runs += [["scripts/rq1_retrieval.py", "--data", deepfashion, "--crop", c] for c in ("det", "det_both")]
        runs += [["scripts/rq1_analysis.py", "--data", deepfashion, "--crop", c] for c in ("gt", "det", "det_both")]
        return runs + [["scripts/rq1_diagnostics.py", "--data", deepfashion]]
    if part == "rq2":
        return [
            ["scripts/run_baselines.py", "--data", data, "--out", "outputs/rq2_validation",
             "--models", "popularity,repurchase,als,bpr,vbpr", "--vectors", vectors],
            ["scripts/run_rq2_ablation.py", "--data", data, "--vectors", vectors],
            ["scripts/rq_significance.py"],
            *(["scripts/run_rq2_v11.py", "--window", window, "--stage", "baselines", "tune", "vbpr",
               "--data", data, "--vectors", vectors] for window in ("full", "84d")),
            ["scripts/rq2_significance_v11.py", "--runs", "outputs/rq2_v11"],
            ["scripts/rq2_significance_v11.py", "--runs", "outputs/rq2_v11_84d"],
        ]
    texts = "outputs/rq3/claude_gen/claude_explanations.tsv"
    return [
        ["scripts/run_rq3.py", "--data", data, "--out", "outputs/rq3/val_template"],
        ["scripts/run_rq3.py", "--data", data, "--out", "outputs/rq3/val_llm", "--generator", "file",
         "--explanations", texts],
        ["scripts/rq3_export_summary.py", "--run", "outputs/rq3/val_llm", "--label", "llm", "--out",
         "outputs/rq3/rq3_llm.json"],
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="H&M folder: transactions_train.csv, articles.csv")
    ap.add_argument("--vectors", default="data/hm_vectors/hm_vectors", help="FashionCLIP vectors of the catalogue")
    ap.add_argument("--deepfashion", default="data/deepfashion")
    ap.add_argument("--only", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    args = ap.parse_args()
    needs = {"tests": [], "rq1": [Path(args.deepfashion) / "Eval"], "rq3": [Path(args.data) / "articles.csv"],
             "rq2": [Path(args.data) / "transactions_train.csv", Path(args.vectors)]}
    skipped = []
    for part in PARTS:
        if part not in args.only:
            continue
        missing = [str(p) for p in needs[part] if not (ROOT / p).exists()]
        if missing and not args.dry_run:
            skipped.append(f"{part} (missing: {', '.join(missing)})")
            continue
        for command in commands(part, args.data, args.vectors, args.deepfashion):
            print("$ python " + " ".join(command), flush=True)
            if not args.dry_run:
                subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
    if skipped:
        raise SystemExit("skipped: " + "; ".join(skipped))


if __name__ == "__main__":
    main()
