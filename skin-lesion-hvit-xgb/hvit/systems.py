"""Prediction systems built on the fine-tuned backbones.

kinds
  single         argmax of one backbone's own classifier head
  soft_vote      mean of the backbones' softmax outputs
  weighted_vote  softmax average weighted by each backbone's macro-F1 on the META set
  lr / mlp / xgb meta-classifier on the CONCATENATED penultimate-layer embeddings
  xgb_pca        XGBoost on PCA-reduced concatenated embeddings (ablation)
  xgb_logits     XGBoost on concatenated logits (prediction-level stacking, ablation)

Every meta-classifier is fitted on the META role only: images the backbones never trained on.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .utils import softmax


def class_weights(y, n_classes: int, power: float) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    return np.where(counts > 0, (len(y) / (n_classes * np.maximum(counts, 1))) ** power, 0.0)


class _MetaBase:
    """Handles training folds that miss a class: probabilities are always returned for all K classes."""

    def __init__(self, n_classes):
        self.n_classes = n_classes

    def _remap(self, y):
        self.classes_ = np.unique(y)
        lut = {c: i for i, c in enumerate(self.classes_)}
        return np.array([lut[v] for v in y])

    def _expand(self, p):
        out = np.zeros((len(p), self.n_classes))
        out[:, self.classes_] = p
        return out


class LRMeta(_MetaBase):
    def __init__(self, n_classes, C=0.01, power=0.5, seed=0):
        super().__init__(n_classes)
        self.C, self.power, self.seed = C, power, seed

    def fit(self, X, y):
        yy = self._remap(y)
        self.scaler = StandardScaler().fit(X)
        sw = class_weights(yy, len(self.classes_), self.power)[yy]
        self.clf = LogisticRegression(C=self.C, max_iter=1000, random_state=self.seed)
        self.clf.fit(self.scaler.transform(X), yy, sample_weight=sw)
        return self

    def predict_proba(self, X):
        return self._expand(self.clf.predict_proba(self.scaler.transform(X)))


class MLPMeta(_MetaBase):
    """Small MLP stacker (the neural meta-learner used by closely related work); same class weighting."""

    def __init__(self, n_classes, hidden=512, dropout=0.3, wd=1e-3, lr=1e-3, epochs=60,
                 batch_size=128, power=0.5, seed=0):
        super().__init__(n_classes)
        self.hidden, self.dropout, self.wd, self.lr = hidden, dropout, wd, lr
        self.epochs, self.batch_size, self.power, self.seed = epochs, batch_size, power, seed

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        yy = self._remap(y)
        self.scaler = StandardScaler().fit(X)
        Xt = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        yt = torch.tensor(yy, dtype=torch.long)
        k = len(self.classes_)
        torch.manual_seed(self.seed)
        net = nn.Sequential(nn.Dropout(0.1), nn.Linear(Xt.shape[1], self.hidden), nn.GELU(),
                            nn.Dropout(self.dropout), nn.Linear(self.hidden, k))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        w = torch.tensor(class_weights(yy, k, self.power), dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                F.cross_entropy(net(Xt[b]), yt[b], weight=w, label_smoothing=0.1).backward()
                opt.step()
        self.net = net.eval().cpu()
        return self

    def predict_proba(self, X):
        import torch

        with torch.no_grad():
            p = torch.softmax(self.net(torch.tensor(self.scaler.transform(X), dtype=torch.float32)), 1).numpy()
        return self._expand(p)


class XGBMeta(_MetaBase):
    def __init__(self, n_classes, params=None, power=0.5, pca=None, seed=0, device="cpu", n_jobs=-1):
        super().__init__(n_classes)
        self.params, self.power, self.pca, self.seed = dict(params or {}), power, pca, seed
        self.device, self.n_jobs = device, n_jobs

    def _tf(self, X):
        if self.pca:
            return self.pca_.transform(self.scaler.transform(X))
        return X

    def fit(self, X, y):
        from xgboost import XGBClassifier

        yy = self._remap(y)
        if self.pca:
            self.scaler = StandardScaler().fit(X)
            nc = int(min(self.pca, X.shape[0] - 1, X.shape[1]))
            self.pca_ = PCA(nc, random_state=self.seed).fit(self.scaler.transform(X))
        self.clf = XGBClassifier(objective="multi:softprob", tree_method="hist", device=self.device,
                                 n_jobs=self.n_jobs, random_state=self.seed, eval_metric="mlogloss",
                                 verbosity=0, **self.params)
        sw = class_weights(yy, len(self.classes_), self.power)[yy]
        self.clf.fit(self._tf(X), yy, sample_weight=sw)
        return self

    def predict_proba(self, X):
        return self._expand(self.clf.predict_proba(self._tf(X)))


# ---------------------------------------------------------------- parameter search (same budget idea for all)
def lr_candidates():
    return [{"C": c} for c in (0.001, 0.01, 0.1)]


def mlp_candidates():
    return [{"hidden": h, "dropout": d} for h, d in product((256, 512), (0.3, 0.5))]


def xgb_candidates(n_iter: int, seed: int):
    space = dict(n_estimators=[150, 300, 500], max_depth=[2, 3, 4, 6], learning_rate=[0.03, 0.05, 0.1],
                 subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.1, 0.25, 0.5], min_child_weight=[1, 3, 5],
                 reg_lambda=[1, 5, 10])
    rng = np.random.default_rng(seed)
    return [{k: v[int(rng.integers(len(v)))] for k, v in space.items()} for _ in range(n_iter)]


def build_estimator(kind, n_classes, params, seed, power, meta_cfg):
    params = dict(params or {})
    if kind == "lr":
        return LRMeta(n_classes, power=power, seed=seed, **params)
    if kind == "mlp":
        return MLPMeta(n_classes, power=power, seed=seed, **params)
    pca = meta_cfg.get("pca_components") if kind == "xgb_pca" else None
    return XGBMeta(n_classes, params=params, power=power, pca=pca, seed=seed,
                   device=meta_cfg.get("device", "cpu"), n_jobs=meta_cfg.get("n_jobs", -1))


def select_params(kind, candidates, X, y, groups, n_classes, seed, meta_cfg):
    """Pick the candidate with the best mean macro-F1 in lesion-grouped CV inside the meta set."""
    power = meta_cfg.get("class_weight_power", 0.5)
    cv = StratifiedGroupKFold(n_splits=meta_cfg.get("cv_folds", 3), shuffle=True, random_state=seed)
    folds = list(cv.split(X, y, groups))
    best, best_score, log = None, -1.0, []
    for params in candidates:
        scores = []
        for tr, va in folds:
            est = build_estimator(kind, n_classes, params, seed, power, meta_cfg).fit(X[tr], y[tr])
            pred = est.predict_proba(X[va]).argmax(1)
            scores.append(f1_score(y[va], pred, average="macro", labels=np.unique(y[va]), zero_division=0))
        s = float(np.mean(scores))
        log.append({"params": params, "cv_macro_f1": s})
        if s > best_score:
            best, best_score = params, s
    return best, log


@dataclass
class FittedSystem:
    name: str
    kind: str
    members: list
    model: object = None
    weights: np.ndarray | None = None

    def features(self, feats):
        key = "logits" if self.kind == "xgb_logits" else "emb"
        return np.concatenate([feats[m][key] for m in self.members], axis=1)

    def predict_proba(self, feats):
        if self.kind == "single":
            return softmax(feats[self.members[0]]["logits"])
        if self.kind == "soft_vote":
            return np.mean([softmax(feats[m]["logits"]) for m in self.members], axis=0)
        if self.kind == "weighted_vote":
            return sum(w * softmax(feats[m]["logits"]) for w, m in zip(self.weights, self.members))
        return self.model.predict_proba(self.features(feats))


def fit_system(name, kind, members, feats, y, n_classes, params=None, seed=0, meta_cfg=None):
    meta_cfg = meta_cfg or {}
    fs = FittedSystem(name, kind, list(members))
    if kind in ("single", "soft_vote"):
        return fs
    if kind == "weighted_vote":
        f1s = [f1_score(y, softmax(feats[m]["logits"]).argmax(1), average="macro",
                        labels=np.unique(y), zero_division=0) for m in members]
        fs.weights = np.array(f1s) / np.sum(f1s)
        return fs
    est = build_estimator(kind, n_classes, params, seed, meta_cfg.get("class_weight_power", 0.5), meta_cfg)
    fs.model = est.fit(fs.features(feats), y)
    return fs
