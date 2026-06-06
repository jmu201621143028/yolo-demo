from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and extract COCO128.")
    parser.add_argument("--output-dir", default="data", help="Directory that will contain coco128/.")
    parser.add_argument("--force", action="store_true", help="Re-download and replace existing data/coco128.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    dataset_dir = output_dir / "coco128"
    zip_path = output_dir / "coco128.zip"

    if dataset_dir.exists() and not args.force:
        print(f"COCO128 already exists at {dataset_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    print(f"Downloading {COCO128_URL}")
    urllib.request.urlretrieve(COCO128_URL, zip_path)

    print(f"Extracting {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(output_dir)

    zip_path.unlink()
    print(f"COCO128 ready at {dataset_dir}")


if __name__ == "__main__":
    main()
