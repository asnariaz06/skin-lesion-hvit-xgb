"""Turn {system: probabilities} into metric tables, CIs, paired tests and figures (numpy/pandas/matplotlib only)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import compute_metrics
from .stats import BOOT_METRICS, bootstrap_report, mcnemar_table
from .utils import ensure_dir

# Palette (validated reference palette, light mode): blue, orange, aqua; neutral text/grid inks.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def df_to_md(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_confusion_matrices(cms: dict, classes, path, ncols=3):
    names = list(cms)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, n in zip(axes.ravel(), names):
        cm = cms[n].astype(float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.axis("on")
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_title(n, fontsize=10)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j] > 0:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.5 else INK)
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_headline(ci_df: pd.DataFrame, path, metric="macro_f1", title=None, highlight="xgb_concat"):
    d = ci_df[ci_df.metric == metric].sort_values("estimate")
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(d) + 1.4))
    y = np.arange(len(d))
    colors = [C1 if s == highlight else "#9c9c9c" for s in d.system]
    ax.barh(y, d.estimate, color=colors, height=0.62)
    ax.errorbar(d.estimate, y, xerr=[d.estimate - d.ci_low, d.ci_high - d.estimate], fmt="none",
                ecolor=INK2, elinewidth=1, capsize=2)
    ax.set_yticks(y, d.system)
    ax.set_xlabel(f"{metric} (95% lesion-level bootstrap CI)")
    ax.set_title(title or f"Test-set {metric}", loc="left", fontsize=11)
    ax.set_xlim(0, min(1.0, float(d.ci_high.max()) + 0.05))
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def evaluate_systems(probs: dict, y, groups, classes, out_dir, reference, n_boot, seed,
                     mel_class="mel", cm_systems=None, title_prefix="Test"):
    out_dir = ensure_dir(out_dir)
    y = np.asarray(y, dtype=int)
    K = len(classes)
    mel_idx = classes.index(mel_class) if mel_class in classes else None
    rows, cms = [], {}
    for name, p in probs.items():
        m, per_class, cm = compute_metrics(y, p, classes, mel_class)
        rows.append({"system": name, **m})
        per_class.to_csv(out_dir / f"per_class_{name}.csv", index=False)
        cms[name] = cm
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)

    ci_df, paired_df = bootstrap_report(probs, y, groups, K, mel_idx, n_boot, seed, reference)
    ci_df.to_csv(out_dir / "bootstrap_ci.csv", index=False)
    paired_df.to_csv(out_dir / "paired_vs_reference.csv", index=False)
    mc = mcnemar_table(probs, y, reference)
    mc.to_csv(out_dir / "mcnemar_vs_reference.csv", index=False)

    wide = {}
    for _, r in ci_df.iterrows():
        wide.setdefault(r.system, {})[r.metric] = f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"
    summary = pd.DataFrame(wide).T[BOOT_METRICS].reset_index().rename(columns={"index": "system"})
    (out_dir / "summary.md").write_text(
        f"# {title_prefix} results (n={len(y)} images, {n_boot} lesion-level bootstrap resamples)\n\n"
        + df_to_md(summary) + "\n\n## Reference vs. each system (paired)\n\n"
        + (df_to_md(paired_df) if len(paired_df) else "n/a") + "\n\n## McNemar (exact)\n\n"
        + (df_to_md(mc, "{:.4g}") if len(mc) else "n/a") + "\n", encoding="utf-8")

    sel = {k: cms[k] for k in (cm_systems or list(cms)) if k in cms}
    if sel:
        plot_confusion_matrices(sel, classes, out_dir / "confusion_matrices.png")
    plot_headline(ci_df, out_dir / "macro_f1_ci.png", "macro_f1", f"{title_prefix} macro-F1", reference)
    plot_headline(ci_df, out_dir / "mel_recall_ci.png", "mel_recall", f"{title_prefix} melanoma recall", reference)
    return metrics_df, ci_df, paired_df, mc
