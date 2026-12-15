#!/usr/bin/env python
"""Download datasets from Kaggle (needs a Kaggle API token: https://www.kaggle.com/settings -> Create New Token,
saved as ~/.kaggle/kaggle.json, or set KAGGLE_USERNAME / KAGGLE_KEY).

  python scripts/0_download_data.py                 # HAM10000 (~5 GB)
  python scripts/0_download_data.py --external      # ISIC 2019 (~9 GB; only its BCN20000 images are used later)

If the API route fails, download the zips in the browser and extract them into the folders in configs/default.yaml.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg  # noqa: E402

HAM_SLUG = "kmader/skin-cancer-mnist-ham10000"
ISIC2019_SLUG = "andrewmvd/isic-2019"


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--external", action="store_true", help="download ISIC 2019 for external validation")
    args = ap.parse_args()
    cfg = get_cfg(args)
    slug, dest = (ISIC2019_SLUG, cfg["paths"]["external_dir"]) if args.external else (HAM_SLUG, cfg["paths"]["raw_dir"])
    Path(dest).mkdir(parents=True, exist_ok=True)
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        print(f"Downloading {slug} -> {dest} (this can take a while)")
        api.dataset_download_files(slug, path=dest, unzip=True, quiet=False)
    except Exception as e:  # noqa: BLE001
        print(f"\nKaggle download failed: {e}\n"
              f"Download https://www.kaggle.com/datasets/{slug} manually and extract it into {dest}")
        sys.exit(1)
    print("done")


if __name__ == "__main__":
    main()
