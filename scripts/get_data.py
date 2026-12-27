"""Download the H&M files that the project may not redistribute.

    python scripts/get_data.py --out data             # transactions and catalogue (about 3.5 GB)
    python scripts/get_data.py --out data --images    # also the images (about 30 GB)

Needs a Kaggle account that has accepted the competition rules, and its API token in the usual place
(``pip install kaggle``). DeepFashion needs a signed agreement with its authors; see docs/datasets.md.
The catalogue vectors are rebuilt with notebooks/hm_item_vectors_kaggle.ipynb on a Kaggle GPU.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "h-and-m-personalized-fashion-recommendations"


def fetch(out: Path, name: str | None) -> None:
    command = [sys.executable, "-m", "kaggle.cli", "competitions", "download", "-c", COMPETITION, "-p", str(out)]
    subprocess.run(command + (["-f", name] if name else []), check=True)
    archive = out / f"{name or COMPETITION}.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
        archive.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--images", action="store_true", help="download the whole competition archive with images")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in (None,) if args.images else ("articles.csv", "transactions_train.csv"):
        fetch(args.out, name)
    print("done:", args.out.resolve())


if __name__ == "__main__":
    main()
