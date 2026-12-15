#!/usr/bin/env python
"""Create a tiny fake HAM10000-style dataset (random coloured blobs) to test the pipeline on a CPU.
The images carry no medical meaning; results are meaningless. Output: data/synthetic/raw"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic/raw")
    ap.add_argument("--lesions_per_class", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows, n = [], 0
    for ci, c in enumerate(CLASSES):
        base = np.array([60 + 25 * ci, 120 - 10 * ci, 90 + 15 * (ci % 3)])
        for l in range(args.lesions_per_class):
            lid = f"SYN_{ci}_{l:04d}"
            for _ in range(int(rng.integers(1, 4))):  # 1-3 images per lesion, like HAM10000
                arr = np.clip(rng.normal(base, 25, (96, 128, 3)), 0, 255).astype(np.uint8)
                im = Image.fromarray(arr)
                r = int(rng.integers(15, 35))
                cx, cy = int(rng.integers(30, 98)), int(rng.integers(30, 66))
                ImageDraw.Draw(im).ellipse([cx - r, cy - r, cx + r, cy + r],
                                           fill=tuple(int(v) for v in np.clip(base * 0.5 + rng.normal(0, 10, 3), 0, 255)))
                iid = f"SYN_{n:06d}"
                n += 1
                im.save(out / "images" / f"{iid}.jpg")
                rows.append({"lesion_id": lid, "image_id": iid, "dx": c, "dx_type": "synthetic",
                             "age": 50, "sex": "unknown", "localization": "back"})
    pd.DataFrame(rows).to_csv(out / "HAM10000_metadata.csv", index=False)
    print(f"wrote {n} synthetic images to {out}")


if __name__ == "__main__":
    main()
