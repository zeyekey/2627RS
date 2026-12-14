"""Unpack DeepFashion Consumer-to-Shop images from the password-protected img.zip.

By default only the images of the test split are unpacked (the RQ1 queries and
gallery: 47,434 consumer + 11,312 shop images); ``--all`` unpacks every image.
The password is typed at the prompt and is never printed, logged or stored.

    python scripts/unzip_deepfashion.py --zip ../img-001.zip --data data/deepfashion
"""

from __future__ import annotations

import argparse
import getpass
import sys
import time
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.deepfashion import load_eval_partition


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, help="path to img.zip (img-001.zip)")
    ap.add_argument("--data", default="data/deepfashion", help="folder that contains Eval/; img/ is created here")
    ap.add_argument("--all", action="store_true", help="unpack all images, not only the test split")
    args = ap.parse_args()

    data_dir = Path(args.data)
    archive = zipfile.ZipFile(args.zip)
    members = {info.filename: info for info in archive.infolist() if not info.is_dir()}

    if args.all:
        wanted = sorted(members)
    else:
        pairs = load_eval_partition(data_dir / "Eval" / "list_eval_partition.txt")
        test = pairs[pairs["split"] == "test"]
        wanted = sorted(set(test["consumer_image"]) | set(test["shop_image"]))
        missing = [name for name in wanted if name not in members]
        if missing:
            raise SystemExit(f"{len(missing)} test images are not in the zip, e.g. {missing[0]}")
    todo = [name for name in wanted if not (data_dir / name).exists() or (data_dir / name).stat().st_size != members[name].file_size]
    print(f"{len(wanted)} images wanted, {len(wanted) - len(todo)} already unpacked, {len(todo)} to unpack")
    if not todo:
        return

    password = getpass.getpass("img.zip password (not shown): ").encode("utf-8")
    try:
        archive.read(todo[0], pwd=password)
    except RuntimeError as err:
        raise SystemExit(f"could not open the zip: {err} (wrong password?)") from None

    start = time.time()
    for i, name in enumerate(todo, 1):
        archive.extract(members[name], data_dir, pwd=password)
        if i % 2000 == 0 or i == len(todo):
            rate = i / max(time.time() - start, 1e-6)
            print(f"  {i}/{len(todo)}  ({rate:.0f} images/s, about {(len(todo) - i) / rate / 60:.1f} min left)", flush=True)
    print(f"done: images are under {data_dir / 'img'}")


if __name__ == "__main__":
    main()
