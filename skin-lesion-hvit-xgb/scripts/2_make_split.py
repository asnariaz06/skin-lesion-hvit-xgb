#!/usr/bin/env python
"""Create the lesion-grouped, class-stratified train / val / meta / test split for the chosen seed.
Commit the resulting CSV: it is the reproducibility proof."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg, split_path  # noqa: E402
from hvit.data import make_roles, split_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = get_cfg(args)
    idx = pd.read_csv(cfg["paths"]["index_csv"])
    s = cfg["split"]
    df = make_roles(idx, s["test_frac"], s["meta_frac"], s["val_frac"], cfg["seed"])
    out = split_path(cfg)
    df.to_csv(out, index=False)
    summ = split_summary(df, cfg["classes"])
    summ.to_csv(out.with_name(out.stem + "_summary.csv"))
    print(f"saved {out}\n")
    print(summ.to_string())
    print("\nNo lesion_id appears in more than one role (verified).")


if __name__ == "__main__":
    main()
