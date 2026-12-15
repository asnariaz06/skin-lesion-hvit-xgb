"""Classification metrics (numpy only). Macro averages are taken over classes present in y_true."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def _div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def auc_binary(pos: np.ndarray, score: np.ndarray) -> float:
    n_pos = int(pos.sum())
    n_neg = len(pos) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def core_metrics(y: np.ndarray, prob: np.ndarray, K: int, mel_idx: int | None = None):
    """Fast metrics used both for the main table and inside the bootstrap."""
    y = np.asarray(y, dtype=int)
    pred = prob.argmax(1)
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    predicted = cm.sum(0)
    sens = _div(tp, support)
    prec = _div(tp, predicted)
    f1 = _div(2 * prec * sens, prec + sens)
    present = support > 0
    aucs = [auc_binary(y == c, prob[:, c]) for c in range(K) if present[c]]
    out = {
        "accuracy": float(tp.sum() / cm.sum()),
        "balanced_accuracy": float(sens[present].mean()),
        "macro_precision": float(prec[present].mean()),
        "macro_recall": float(sens[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "roc_auc_macro": float(np.nanmean(aucs)),
        "mel_recall": float(sens[mel_idx]) if mel_idx is not None and present[mel_idx] else float("nan"),
    }
    return out, cm, dict(sens=sens, prec=prec, f1=f1, support=support, present=present, tp=tp, predicted=predicted)


def compute_metrics(y, prob, classes, mel_class: str | None = "mel"):
    """Full metric set. Returns (summary dict, per-class DataFrame, confusion matrix)."""
    K = len(classes)
    mel_idx = classes.index(mel_class) if mel_class in classes else None
    out, cm, d = core_metrics(y, prob, K, mel_idx)
    total = cm.sum()
    fp = d["predicted"] - d["tp"]
    fn = d["support"] - d["tp"]
    tn = total - d["tp"] - fp - fn
    spec = _div(tn, tn + fp)
    present = d["present"]
    out["macro_specificity"] = float(spec[present].mean())
    out["weighted_f1"] = float((d["f1"] * d["support"]).sum() / d["support"].sum())
    y = np.asarray(y, dtype=int)
    out["mel_f1"] = float(d["f1"][mel_idx]) if mel_idx is not None and present[mel_idx] else float("nan")
    per_class = pd.DataFrame(
        {
            "class": classes,
            "support": d["support"],
            "sensitivity": d["sens"],
            "specificity": spec,
            "precision": d["prec"],
            "f1": d["f1"],
            "auc": [auc_binary(y == c, prob[:, c]) if present[c] else np.nan for c in range(K)],
        }
    )
    return out, per_class, cm
