"""Torch-free data utilities: image index, resized-image cache and the lesion-grouped split."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

try:
    from tqdm import tqdm
except ImportError:  # progress bar is optional
    def tqdm(it, **_):
        return it

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def find_images(root) -> dict:
    """Map file stem -> path for every image below root (first hit wins)."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            out.setdefault(p.stem, p)
    return out


def resize_to_cache(pairs, size: int, workers: int = 8, desc: str = "caching images") -> None:
    """Resize (src, dst) pairs to size x size JPEGs. Existing outputs are skipped."""

    def _one(pair):
        src, dst = pair
        dst = Path(dst)
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(dst, quality=95)

    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(_one, pairs), total=len(pairs), desc=desc))


def build_ham_index(raw_dir, processed_dir, classes, cache_size) -> pd.DataFrame:
    raw = Path(raw_dir)
    metas = sorted(raw.rglob("HAM10000_metadata*.csv"))
    if not metas:
        raise FileNotFoundError(
            f"HAM10000_metadata.csv not found under {raw}. Run scripts/0_download_data.py or "
            "download the Kaggle dataset 'kmader/skin-cancer-mnist-ham10000' manually and extract it there."
        )
    meta = pd.read_csv(metas[0])
    need = {"lesion_id", "image_id", "dx"}
    if not need.issubset(meta.columns):
        raise ValueError(f"metadata must contain columns {need}; found {list(meta.columns)}")
    images = find_images(raw)
    missing = sorted(set(meta.image_id) - set(images))
    if missing:
        raise FileNotFoundError(f"{len(missing)} images listed in the metadata were not found, e.g. {missing[:3]}")
    c2i = {c: i for i, c in enumerate(classes)}
    unknown = set(meta.dx) - set(c2i)
    if unknown:
        raise ValueError(f"unknown diagnosis codes in metadata: {unknown}")
    meta = meta.drop_duplicates("image_id").copy()
    meta["label"] = meta.dx.map(c2i).astype(int)
    meta["path"] = [str(Path(processed_dir) / f"{i}.jpg") for i in meta.image_id]
    resize_to_cache([(images[i], p) for i, p in zip(meta.image_id, meta.path)], cache_size)
    return meta[["image_id", "lesion_id", "dx", "label", "path"]].reset_index(drop=True)


def _take_fraction(df: pd.DataFrame, frac: float, seed: int):
    n_splits = max(2, int(round(1.0 / frac)))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, held = next(iter(cv.split(df, df["label"], groups=df["lesion_id"])))
    return df.index[held]


def make_roles(index_df: pd.DataFrame, test_frac: float, meta_frac: float, val_frac: float, seed: int) -> pd.DataFrame:
    """Assign every image a role (train/val/meta/test). Splits are grouped by lesion_id (no lesion is shared
    between roles) and stratified by class, so multi-image lesions can never leak across roles."""
    df = index_df.reset_index(drop=True).copy()
    df["role"] = "train"
    left = 1.0
    for k, (role, frac) in enumerate([("test", test_frac), ("meta", meta_frac), ("val", val_frac)]):
        pool = df[df.role == "train"]
        idx = _take_fraction(pool, frac / left, seed + k)
        df.loc[idx, "role"] = role
        left -= frac
    if not (df.groupby("lesion_id")["role"].nunique() == 1).all():
        raise RuntimeError("lesion leakage detected between roles")
    counts = pd.crosstab(df["role"], df["label"])
    if (counts.values == 0).any():
        raise ValueError(f"some class is missing from a role:\n{counts}")
    return df


def split_summary(df: pd.DataFrame, classes) -> pd.DataFrame:
    t = pd.crosstab(df["role"], df["dx"]).reindex(columns=classes).fillna(0).astype(int)
    t["total_images"] = t.sum(axis=1)
    t["lesions"] = df.groupby("role")["lesion_id"].nunique()
    t["share_%"] = (100 * t["total_images"] / t["total_images"].sum()).round(1)
    return t.reindex(["train", "val", "meta", "test"])
