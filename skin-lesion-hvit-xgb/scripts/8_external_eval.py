#!/usr/bin/env python
"""External validation on the BCN20000 images contained in ISIC 2019 (inference only, no retraining).

Why only BCN20000? ISIC 2019 also contains the HAM10000 images, which would leak. Rows whose lesion_id starts with
'BCN' are kept, and any image_id that appears in the HAM10000 index is dropped as a second safety net.
SCC and UNK (no HAM10000 class) are excluded. Download: python scripts/0_download_data.py --external
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg, run_dir  # noqa: E402
from hvit.data import find_images, resize_to_cache  # noqa: E402
from hvit.models import extract, load_for_inference, norm_stats  # noqa: E402
from hvit.report import evaluate_systems  # noqa: E402
from hvit.torch_data import build_transform, make_loader  # noqa: E402
from hvit.utils import ensure_dir, get_device  # noqa: E402

ISIC_TO_HAM = {"MEL": "mel", "NV": "nv", "BCC": "bcc", "AK": "akiec", "BKL": "bkl", "DF": "df", "VASC": "vasc"}


def build_external_table(cfg) -> pd.DataFrame:
    root = Path(cfg["paths"]["external_dir"])
    gts = [p for p in root.rglob("*GroundTruth*.csv") if "Test" not in p.name]
    mds = [p for p in root.rglob("*Metadata*.csv") if "Test" not in p.name]
    if not gts or not mds:
        raise SystemExit(f"ISIC 2019 ground-truth / metadata CSVs not found under {root}. "
                         "Run scripts/0_download_data.py --external or extract the dataset there.")
    gt, md = pd.read_csv(gts[0]), pd.read_csv(mds[0])
    if "lesion_id" not in md.columns:
        raise SystemExit("metadata has no 'lesion_id' column, so BCN20000 images cannot be isolated safely. "
                         "Refusing to continue (would risk HAM10000 leakage).")
    df = gt.merge(md, on="image")
    df = df[df["lesion_id"].astype(str).str.startswith("BCN")].copy()
    if df.empty:
        raise SystemExit("no rows with lesion_id starting with 'BCN' were found - cannot build a leakage-free set.")
    cols = [c for c in ISIC_TO_HAM if c in df.columns]
    df["dx"] = df[cols + [c for c in ("SCC", "UNK") if c in df.columns]].idxmax(axis=1)
    df = df[df["dx"].isin(ISIC_TO_HAM)].copy()
    df["dx"] = df["dx"].map(ISIC_TO_HAM)
    ham_ids = set(pd.read_csv(cfg["paths"]["index_csv"]).image_id)
    n0 = len(df)
    df = df[~df["image"].isin(ham_ids)].copy()
    if len(df) != n0:
        print(f"dropped {n0 - len(df)} images that also occur in HAM10000")
    c2i = {c: i for i, c in enumerate(cfg["classes"])}
    df["label"] = df["dx"].map(c2i).astype(int)
    imgs = find_images(root)
    df = df[df["image"].isin(imgs)].copy()
    out_dir = Path(cfg["paths"]["external_processed_dir"])
    df["path"] = [str(out_dir / f"{i}.jpg") for i in df["image"]]
    resize_to_cache([(imgs[i], p) for i, p in zip(df["image"], df["path"])], cfg["data"]["cache_size"],
                    desc="caching external images")
    df = df.rename(columns={"image": "image_id"})
    df["lesion_id"] = df["lesion_id"].fillna(df["image_id"]).astype(str)
    return df[["image_id", "lesion_id", "dx", "label", "path"]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = get_cfg(args)
    rd = run_dir(cfg)
    out = ensure_dir(rd / "external")
    ext = build_external_table(cfg)
    print(f"external set: {len(ext)} images, {ext.lesion_id.nunique()} lesions\n{ext.dx.value_counts().to_string()}")
    ext.to_csv(out / "external_index.csv", index=False)

    fitted = joblib.load(rd / "systems.joblib")
    needed = sorted({m for s in fitted.values() for m in s.members})
    device = get_device()
    K = len(cfg["classes"])
    feats = {}
    for m in needed:
        ck = rd / "checkpoints" / f"{m}.pt"
        if not ck.exists():
            raise SystemExit(f"checkpoint missing: {ck} (train with train.save_checkpoints=true)")
        model = load_for_inference(ck, cfg["models"][m]["timm_name"], K, device)
        mean, std = norm_stats(model)
        loader = make_loader(ext, build_transform(cfg["data"]["img_size"], mean, std, False),
                             2 * cfg["train"]["batch_size"], False, cfg["data"]["num_workers"])
        emb, lg, _ = extract(model, loader, device, bool(cfg["train"]["amp"]))
        feats[m] = {"emb": emb.astype(np.float32), "logits": lg.astype(np.float32)}
        del model
        torch.cuda.empty_cache()

    probs = {n: s.predict_proba(feats) for n, s in fitted.items()}
    e = cfg["eval"]
    m, *_ = evaluate_systems(probs, ext.label.values, ext.lesion_id.values, cfg["classes"], out,
                             e["reference_system"], e["n_boot"], cfg["seed"], cfg["mel_class"],
                             e["confusion_matrix_systems"], title_prefix="External (BCN20000)")
    cols = ["system", "accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro", "mel_recall"]
    print(m[cols].sort_values("macro_f1", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
