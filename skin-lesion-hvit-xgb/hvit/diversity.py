"""Complementarity analysis: CKA between embeddings, disagreement / double-fault / Q-statistic, oracle accuracy."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .report import INK, INK2, style_axes


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    num = np.linalg.norm(Y.T @ X, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / den) if den > 0 else float("nan")


def cka_matrix(embs: dict) -> pd.DataFrame:
    names = list(embs)
    M = np.eye(len(names))
    for i, j in combinations(range(len(names)), 2):
        M[i, j] = M[j, i] = linear_cka(embs[names[i]].astype(np.float64), embs[names[j]].astype(np.float64))
    return pd.DataFrame(M, index=names, columns=names)


def pairwise_error_diversity(preds: dict, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for a, b in combinations(preds, 2):
        ca, cb = preds[a] == y, preds[b] == y
        n11, n00 = (ca & cb).sum(), (~ca & ~cb).sum()
        n10, n01 = (ca & ~cb).sum(), (~ca & cb).sum()
        q = (n11 * n00 - n01 * n10) / max(n11 * n00 + n01 * n10, 1)
        rows.append({"model_a": a, "model_b": b, "disagreement": float((preds[a] != preds[b]).mean()),
                     "double_fault": float(n00 / len(y)), "q_statistic": float(q),
                     "oracle_accuracy_pair": float((ca | cb).mean())})
    return pd.DataFrame(rows)


def oracle_accuracy(preds: dict, y: np.ndarray) -> float:
    return float(np.any([p == y for p in preds.values()], axis=0).mean())


def plot_cka(M: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(M.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(M)), M.columns)
    ax.set_yticks(range(len(M)), M.index)
    for i in range(len(M)):
        for j in range(len(M)):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.55 else INK, fontsize=10)
    ax.set_title("Linear CKA between embeddings (test set)", loc="left", fontsize=10)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
