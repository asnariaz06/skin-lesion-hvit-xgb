#!/usr/bin/env python
"""Fit every prediction system on the META role and predict the TEST role.

Systems: single backbones, soft/weighted voting, LR / MLP / XGBoost on concatenated embeddings,
XGBoost on logits, XGBoost on PCA embeddings, XGBoost on single backbones and backbone pairs.
Hyper-parameters of LR / MLP / XGBoost are chosen by lesion-grouped CV inside the META set (same protocol for all).
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg, run_dir, split_path  # noqa: E402
from hvit.features import feature_path, load_role  # noqa: E402
from hvit.systems import (fit_system, lr_candidates, mlp_candidates, select_params,  # noqa: E402
                          xgb_candidates)
from hvit.utils import ensure_dir, get_logger, save_json, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = get_cfg(args)
    rd = run_dir(cfg)
    log = get_logger("stack", rd / "logs" / "stack.log")
    seed_everything(cfg["seed"])
    K, mc, seed = len(cfg["classes"]), cfg["meta"], cfg["seed"]

    ens = list(cfg["ensemble"])
    trained = [m for m in cfg["models"] if feature_path(rd, m).exists()]
    missing = [m for m in ens if m not in trained]
    if missing:
        raise SystemExit(f"train these models first (scripts/3_train_models.py): {missing}")

    meta_f, y_meta, ids_meta = load_role(rd, trained, "meta")
    test_f, y_test, ids_test = load_role(rd, trained, "test")
    split = pd.read_csv(split_path(cfg)).set_index("image_id")
    g_meta = split.loc[ids_meta, "lesion_id"].values
    log.info(f"meta n={len(y_meta)}  test n={len(y_test)}  models={trained}")

    # --- light, equal-budget hyper-parameter selection on the full concatenated embeddings
    X_meta = np.concatenate([meta_f[m]["emb"] for m in ens], axis=1)
    chosen = {}
    for kind, cands in (("lr", lr_candidates()), ("mlp", mlp_candidates()),
                        ("xgb", xgb_candidates(mc["xgb_search_iter"], seed))):
        best, trace = select_params(kind, cands, X_meta, y_meta, g_meta, K, seed, mc)
        chosen[kind] = {"best": best, "trace": trace}
        log.info(f"tuned {kind}: {best}")
    save_json(chosen, rd / "tuned_params.json")
    px = chosen["xgb"]["best"]

    # --- define systems
    plan = [(f"single_{m}", "single", [m], None) for m in trained]
    plan += [("soft_vote", "soft_vote", ens, None), ("weighted_vote", "weighted_vote", ens, None),
             ("lr_concat", "lr", ens, chosen["lr"]["best"]), ("mlp_concat", "mlp", ens, chosen["mlp"]["best"]),
             ("xgb_concat", "xgb", ens, px), ("xgb_logits_concat", "xgb_logits", ens, px),
             ("xgb_pca_concat", "xgb_pca", ens, px)]
    plan += [(f"xgb_single_{m}", "xgb", [m], px) for m in ens]
    plan += [(f"xgb_pair_{a}_{b}", "xgb", [a, b], px) for a, b in combinations(ens, 2)]

    fitted, pred_dir = {}, ensure_dir(rd / "predictions")
    for name, kind, members, params in plan:
        fs = fit_system(name, kind, members, meta_f, y_meta, K, params, seed, mc)
        proba = fs.predict_proba(test_f)
        fitted[name] = fs
        np.savez_compressed(pred_dir / f"{name}.npz", probs=proba, y=y_test, ids=ids_test)
        acc = float((proba.argmax(1) == y_test).mean())
        log.info(f"{name:24s} test acc={acc:.4f}")
    joblib.dump(fitted, rd / "systems.joblib")
    pd.Series({n: [s.kind, s.members] for n, s in fitted.items()}).to_json(rd / "systems_index.json")
    log.info(f"saved predictions -> {pred_dir}")


if __name__ == "__main__":
    main()
