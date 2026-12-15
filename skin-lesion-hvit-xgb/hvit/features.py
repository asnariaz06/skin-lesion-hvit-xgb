"""Feature store: embeddings + logits per model and per role, saved as compressed .npz."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROLES = ("val", "meta", "test")


def save_features(path, roles: dict) -> None:
    """roles[role] = dict(ids, y, emb, logits)."""
    arrays = {f"{r}_{k}": np.asarray(v) for r, d in roles.items() for k, v in d.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_features(path) -> dict:
    z = np.load(path, allow_pickle=False)
    roles: dict = {}
    for key in z.files:
        r, k = key.split("_", 1)
        roles.setdefault(r, {})[k] = z[key]
    return roles


def feature_path(run_dir, name) -> Path:
    return Path(run_dir) / "features" / f"{name}.npz"


def load_role(run_dir, names, role):
    """Returns (feats, y, ids) where feats[name] = {'emb', 'logits'}. Checks all models saw the same images."""
    feats, y, ids = {}, None, None
    for n in names:
        d = load_features(feature_path(run_dir, n))[role]
        if ids is None:
            ids, y = d["ids"], d["y"]
        elif not np.array_equal(ids, d["ids"]):
            raise RuntimeError(f"image order differs between models for role '{role}'")
        feats[n] = {"emb": d["emb"].astype(np.float32), "logits": d["logits"].astype(np.float32)}
    return feats, np.asarray(y, dtype=int), np.asarray(ids)
