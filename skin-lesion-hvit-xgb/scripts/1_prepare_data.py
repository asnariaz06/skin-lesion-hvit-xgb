#!/usr/bin/env python
"""Index HAM10000 and cache every image resized to cache_size x cache_size (makes training much faster)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg  # noqa: E402
from hvit.data import build_ham_index  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = get_cfg(args)
    p = cfg["paths"]
    df = build_ham_index(p["raw_dir"], p["processed_dir"], cfg["classes"], cfg["data"]["cache_size"])
    Path(p["index_csv"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p["index_csv"], index=False)
    print(f"{len(df)} images, {df.lesion_id.nunique()} lesions -> {p['index_csv']}")
    print(df.dx.value_counts().to_string())


if __name__ == "__main__":
    main()
