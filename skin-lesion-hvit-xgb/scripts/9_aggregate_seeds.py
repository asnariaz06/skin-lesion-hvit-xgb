#!/usr/bin/env python
"""Aggregate internal (and external, if present) metrics across seeds: mean +/- std over independent splits."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg  # noqa: E402
from hvit.report import df_to_md  # noqa: E402
from hvit.utils import ensure_dir  # noqa: E402

KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro", "mel_recall"]


def aggregate(files, label):
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["seed"] = f.parents[1].name if label == "internal" else f.parents[1].name
        frames.append(d)
    if not frames:
        return None
    d = pd.concat(frames)
    g = d.groupby("system")[KEYS].agg(["mean", "std"])
    out = pd.DataFrame({"system": g.index, "n_seeds": d.groupby("system")["seed"].nunique().values})
    for k in KEYS:
        out[k] = [f"{m:.3f} ± {0.0 if pd.isna(s) else s:.3f}" for m, s in zip(g[(k, "mean")], g[(k, "std")])]
    out["_sort"] = g[("macro_f1", "mean")].values
    return out.sort_values("_sort", ascending=False).drop(columns="_sort")


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = get_cfg(args)
    root = Path(cfg["paths"]["outputs"])
    out = ensure_dir(root / "aggregate")
    for label, pattern in (("internal", "seed*/internal/metrics.csv"), ("external", "seed*/external/metrics.csv")):
        res = aggregate(sorted(root.glob(pattern)), label)
        if res is None:
            continue
        res.to_csv(out / f"{label}_mean_std.csv", index=False)
        (out / f"{label}_mean_std.md").write_text(df_to_md(res), encoding="utf-8")
        print(f"\n== {label} ==\n{res.to_string(index=False)}")


if __name__ == "__main__":
    main()
