#!/usr/bin/env python
"""Explainability.

(a) Which backbone does the stacked XGBoost rely on? Exact TreeSHAP contributions (xgboost pred_contribs) on the
    TEST set, aggregated per backbone and per class.
(b) Where does each backbone look? Attention rollout (ViT, BEiT) / Grad-CAM (Swin) on selected test images.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg, run_dir, split_path  # noqa: E402
from hvit.features import load_role  # noqa: E402
from hvit.models import load_for_inference, norm_stats  # noqa: E402
from hvit.report import C1, C2, C3, INK, INK2, style_axes  # noqa: E402
from hvit.utils import ensure_dir, get_device  # noqa: E402
from hvit.xai import saliency_for  # noqa: E402
import joblib  # noqa: E402


def shap_by_backbone(cfg, rd, out):
    import xgboost as xgb

    classes, ens = cfg["classes"], cfg["ensemble"]
    fitted = joblib.load(rd / "systems.joblib")
    fs = fitted["xgb_concat"]
    feats, y, _ = load_role(rd, ens, "test")
    X = fs.features(feats)
    booster = fs.model.clf.get_booster()
    contrib = booster.predict(xgb.DMatrix(X), pred_contribs=True)  # (n, n_classes, n_features + 1)
    contrib = np.abs(contrib[..., :-1])
    if contrib.ndim != 3:
        raise RuntimeError(f"unexpected pred_contribs shape {contrib.shape}")
    dims = [feats[m]["emb"].shape[1] for m in ens]
    bounds = np.cumsum([0] + dims)
    per_class = np.zeros((len(ens), contrib.shape[1]))
    for i in range(len(ens)):
        per_class[i] = contrib[:, :, bounds[i]:bounds[i + 1]].sum(2).mean(0)
    cls_names = [classes[c] for c in fs.model.classes_]
    df = pd.DataFrame(per_class.T, index=cls_names, columns=ens)
    share = df.div(df.sum(1), axis=0) * 100
    overall = per_class.sum(1) / per_class.sum() * 100
    share.round(2).to_csv(out / "shap_share_per_class_pct.csv")
    pd.Series(overall, index=ens, name="share_pct").round(2).to_csv(out / "shap_share_overall_pct.csv")

    cols = [C1, C2, C3, "#9c9c9c"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    left = np.zeros(len(share))
    for i, m in enumerate(ens):
        ax.barh(share.index, share[m], left=left, color=cols[i % 4], edgecolor="white", linewidth=1.5, label=m)
        left += share[m].values
    ax.set_xlabel("share of mean |TreeSHAP| attribution (%)")
    ax.set_title("Which backbone drives the XGBoost decision (test set)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, ncol=len(ens), loc="upper center", bbox_to_anchor=(0.5, -0.18), labelcolor=INK2)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "shap_backbone_share.png", dpi=200)
    plt.close(fig)
    print("overall attribution share (%):", dict(zip(ens, overall.round(1))))


def saliency_figures(cfg, rd, out):
    device = get_device()
    classes, ens = cfg["classes"], cfg["ensemble"]
    ex = cfg["explain"]
    split = pd.read_csv(split_path(cfg))
    test = split[split.role == "test"].set_index("image_id")
    z = np.load(rd / "predictions" / "xgb_concat.npz", allow_pickle=False)
    ids, y, pred = z["ids"], z["y"], z["probs"].argmax(1)

    chosen = []
    rng = np.random.default_rng(cfg["seed"])
    for c in range(len(classes)):
        ok = np.where((y == c) & (pred == c))[0]
        if len(ok):
            chosen += [(i, "correct") for i in rng.choice(ok, min(ex["n_samples_per_class"], len(ok)), replace=False)]
    mel = classes.index(cfg["mel_class"])
    wrong = np.where((y == mel) & (pred != mel))[0]
    if len(wrong):
        chosen += [(i, "missed") for i in rng.choice(wrong, min(ex["n_misclassified_mel"], len(wrong)), replace=False)]

    models = {}
    for m in ens:
        ck = rd / "checkpoints" / f"{m}.pt"
        if ck.exists():
            models[m] = load_for_inference(ck, cfg["models"][m]["timm_name"], len(classes), device)
    if not models:
        print("no checkpoints found; set train.save_checkpoints=true. Skipping saliency.")
        return
    size = cfg["data"]["img_size"]
    fig, axes = plt.subplots(len(chosen), 1 + len(models), figsize=(2.3 * (1 + len(models)), 2.3 * len(chosen)),
                             squeeze=False)
    for r, (i, kind) in enumerate(chosen):
        im = Image.open(test.loc[ids[i], "path"]).convert("RGB").resize((size, size))
        axes[r, 0].imshow(im)
        axes[r, 0].set_title(f"true {classes[y[i]]}\npred {classes[pred[i]]} ({kind})", fontsize=8, color=INK)
        for c, (m, model) in enumerate(models.items(), start=1):
            mean, std = norm_stats(model)
            x = ((torch.tensor(np.asarray(im), dtype=torch.float32) / 255 - torch.tensor(mean)) / torch.tensor(std))
            x = x.permute(2, 0, 1)[None].to(device)
            cam = saliency_for(model, m, x)
            axes[r, c].imshow(im)
            axes[r, c].imshow(cam, cmap="jet", alpha=0.45)
            if r == 0:
                axes[r, c].set_title(m, fontsize=9, color=INK)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "saliency_examples.png", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--skip_shap", action="store_true")
    ap.add_argument("--skip_saliency", action="store_true")
    args = ap.parse_args()
    cfg = get_cfg(args)
    rd = run_dir(cfg)
    out = ensure_dir(rd / "explain")
    if not args.skip_shap:
        shap_by_backbone(cfg, rd, out)
    if not args.skip_saliency:
        saliency_figures(cfg, rd, out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
