#!/usr/bin/env python
"""Metrics, lesion-level bootstrap CIs, paired tests and figures for all systems on the TEST role."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg, run_dir, split_path  # noqa: E402
from hvit.report import evaluate_systems  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = get_cfg(args)
    rd = run_dir(cfg)
    probs, y, ids = {}, None, None
    for f in sorted((rd / "predictions").glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        probs[f.stem], y, ids = z["probs"], z["y"], z["ids"]
    if not probs:
        raise SystemExit("no predictions found - run scripts/4_stack.py first")
    groups = pd.read_csv(split_path(cfg)).set_index("image_id").loc[ids, "lesion_id"].values
    e = cfg["eval"]
    m, ci, paired, mc = evaluate_systems(probs, y, groups, cfg["classes"], rd / "internal", e["reference_system"],
                                         e["n_boot"], cfg["seed"], cfg["mel_class"], e["confusion_matrix_systems"])
    cols = ["system", "accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro", "mel_recall"]
    print(m[cols].sort_values("macro_f1", ascending=False).round(4).to_string(index=False))
    print(f"\nfull tables and figures -> {rd / 'internal'}")


if __name__ == "__main__":
    main()
