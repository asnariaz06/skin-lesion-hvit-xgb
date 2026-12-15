"""Uncertainty and significance: lesion-level cluster bootstrap, paired deltas, McNemar's exact test."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .metrics import core_metrics

BOOT_METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro", "mel_recall"]


def cluster_bootstrap_indices(groups, n_boot: int, seed: int):
    """Resample whole lesions (groups) with replacement, so correlated images stay together."""
    codes, uniq = pd.factorize(pd.Series(groups).astype(str))
    members = [np.where(codes == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[i] for i in pick]))
    return out


def bootstrap_report(probs: dict, y, groups, K: int, mel_idx, n_boot: int, seed: int, reference: str):
    """Returns (ci_df, paired_df). ci_df: estimate and 95% CI per system/metric.
    paired_df: reference minus system differences with 95% CI on identical resamples."""
    y = np.asarray(y, dtype=int)
    idxs = cluster_bootstrap_indices(groups, n_boot, seed)
    boot = {}
    for name, p in probs.items():
        arr = np.zeros((n_boot, len(BOOT_METRICS)))
        for b, ix in enumerate(idxs):
            m, _, _ = core_metrics(y[ix], p[ix], K, mel_idx)
            arr[b] = [m[k] for k in BOOT_METRICS]
        boot[name] = arr
    rows = []
    for name, p in probs.items():
        point, _, _ = core_metrics(y, p, K, mel_idx)
        for j, k in enumerate(BOOT_METRICS):
            lo, hi = np.nanpercentile(boot[name][:, j], [2.5, 97.5])
            rows.append({"system": name, "metric": k, "estimate": point[k], "ci_low": lo, "ci_high": hi})
    ci_df = pd.DataFrame(rows)

    prow = []
    if reference in probs:
        for name in probs:
            if name == reference:
                continue
            for j, k in enumerate(BOOT_METRICS):
                d = boot[reference][:, j] - boot[name][:, j]
                d = d[~np.isnan(d)]
                if len(d) == 0:
                    continue
                lo, hi = np.percentile(d, [2.5, 97.5])
                p_two = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
                prow.append({"system": name, "metric": k, "delta_ref_minus_system": d.mean(),
                             "ci_low": lo, "ci_high": hi, "p_boot": p_two})
    return ci_df, pd.DataFrame(prow)


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact (binomial) McNemar test on paired correctness. Treats images as independent;
    use together with the lesion-level bootstrap."""
    b = int((correct_a & ~correct_b).sum())  # A right, B wrong
    c = int((~correct_a & correct_b).sum())  # A wrong, B right
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "p_value": p}


def mcnemar_table(probs: dict, y, reference: str) -> pd.DataFrame:
    y = np.asarray(y)
    if reference not in probs:
        return pd.DataFrame()
    ref = probs[reference].argmax(1) == y
    rows = []
    for name, p in probs.items():
        if name == reference:
            continue
        r = mcnemar_exact(ref, p.argmax(1) == y)
        rows.append({"system": name, "reference_only_correct": r["a_only_correct"],
                     "system_only_correct": r["b_only_correct"], "p_value": r["p_value"]})
    return pd.DataFrame(rows)
