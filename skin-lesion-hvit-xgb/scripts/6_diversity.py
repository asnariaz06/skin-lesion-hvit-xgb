#!/usr/bin/env python
"""Do the backbones make different errors and learn different representations? (CKA, disagreement, oracle)."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg, run_dir  # noqa: E402
from hvit.diversity import cka_matrix, oracle_accuracy, pairwise_error_diversity, plot_cka  # noqa: E402
from hvit.features import load_role  # noqa: E402
from hvit.utils import ensure_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = get_cfg(args)
    rd = run_dir(cfg)
    out = ensure_dir(rd / "diversity")
    names = list(cfg["ensemble"])
    feats, y, _ = load_role(rd, names, "test")

    cka = cka_matrix({n: feats[n]["emb"] for n in names})
    cka.to_csv(out / "cka_test.csv")
    plot_cka(cka, out / "cka_test.png")

    preds = {n: feats[n]["logits"].argmax(1) for n in names}
    div = pairwise_error_diversity(preds, y)
    div.to_csv(out / "error_diversity.csv", index=False)
    single_acc = {n: float((p == y).mean()) for n, p in preds.items()}
    summary = pd.DataFrame([{"model": n, "accuracy": a} for n, a in single_acc.items()]
                           + [{"model": "oracle (any model correct)", "accuracy": oracle_accuracy(preds, y)}])
    summary.to_csv(out / "oracle_accuracy.csv", index=False)
    print("CKA\n", cka.round(3).to_string(), "\n\nError diversity\n", div.round(3).to_string(index=False),
          "\n\n", summary.round(4).to_string(index=False))
    print(f"\nTip: compare these with xgb_single_*, xgb_pair_* and xgb_concat in internal/metrics.csv "
          "to see whether each added backbone helps.")


if __name__ == "__main__":
    main()
