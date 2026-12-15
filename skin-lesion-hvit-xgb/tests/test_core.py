"""Torch-free unit tests: split leakage, metrics, bootstrap, systems. Run: python -m pytest tests -q  (or python tests/test_core.py)"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.data import make_roles  # noqa: E402
from hvit.metrics import auc_binary, compute_metrics  # noqa: E402
from hvit.stats import bootstrap_report, mcnemar_exact  # noqa: E402
from hvit.systems import fit_system  # noqa: E402
from hvit.utils import softmax  # noqa: E402

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def fake_index(n_lesions_per_class=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(7):
        for l in range(n_lesions_per_class):
            for k in range(int(rng.integers(1, 4))):
                rows.append({"image_id": f"i{c}_{l}_{k}", "lesion_id": f"L{c}_{l}", "dx": CLASSES[c], "label": c,
                             "path": "x"})
    return pd.DataFrame(rows)


def test_split_has_no_lesion_leakage_and_all_classes():
    df = make_roles(fake_index(), 0.15, 0.15, 0.10, seed=3)
    assert (df.groupby("lesion_id")["role"].nunique() == 1).all()
    assert set(df.role) == {"train", "val", "meta", "test"}
    shares = df.role.value_counts(normalize=True)
    assert abs(shares["test"] - 0.15) < 0.05 and abs(shares["train"] - 0.60) < 0.07
    assert (pd.crosstab(df.role, df.label).values > 0).all()


def test_split_is_reproducible():
    a = make_roles(fake_index(), 0.15, 0.15, 0.10, seed=5)
    b = make_roles(fake_index(), 0.15, 0.15, 0.10, seed=5)
    assert (a.role.values == b.role.values).all()


def test_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    pos = rng.random(300) < 0.3
    s = rng.random(300) + pos * 0.4
    assert abs(auc_binary(pos, s) - roc_auc_score(pos, s)) < 1e-9


def test_metrics_vs_sklearn():
    from sklearn.metrics import balanced_accuracy_score, f1_score

    rng = np.random.default_rng(1)
    y = rng.integers(0, 7, 400)
    p = softmax(rng.normal(size=(400, 7)) + np.eye(7)[y] * 1.5)
    m, pc, cm = compute_metrics(y, p, CLASSES)
    pred = p.argmax(1)
    assert abs(m["macro_f1"] - f1_score(y, pred, average="macro")) < 1e-9
    assert abs(m["balanced_accuracy"] - balanced_accuracy_score(y, pred)) < 1e-9
    assert cm.sum() == 400 and len(pc) == 7


def test_bootstrap_and_mcnemar():
    rng = np.random.default_rng(2)
    n = 300
    y = rng.integers(0, 7, n)
    groups = np.repeat(np.arange(n // 2), 2)
    good = softmax(rng.normal(size=(n, 7)) + np.eye(7)[y] * 3)
    bad = softmax(rng.normal(size=(n, 7)) + np.eye(7)[y] * 0.5)
    ci, paired = bootstrap_report({"good": good, "bad": bad}, y, groups, 7, 4, n_boot=100, seed=0, reference="good")
    r = ci[(ci.system == "good") & (ci.metric == "macro_f1")].iloc[0]
    assert r.ci_low <= r.estimate <= r.ci_high
    d = paired[(paired.system == "bad") & (paired.metric == "macro_f1")].iloc[0]
    assert d.delta_ref_minus_system > 0
    assert mcnemar_exact(np.array([1, 1, 1, 0], bool), np.array([0, 0, 0, 0], bool))["p_value"] < 0.5


def test_systems_voting_and_lr():
    rng = np.random.default_rng(3)
    n = 280
    y = np.repeat(np.arange(7), n // 7)
    feats = {m: {"emb": (rng.normal(size=(n, 16)) + np.eye(7)[y] @ rng.normal(size=(7, 16)) * 2).astype(np.float32),
                 "logits": (rng.normal(size=(n, 7)) + np.eye(7)[y] * 2).astype(np.float32)} for m in ("a", "b")}
    for kind in ("single", "soft_vote", "weighted_vote", "lr", "xgb_logits_dummy"):
        if kind == "xgb_logits_dummy":
            continue
        fs = fit_system(kind, kind, ["a", "b"] if kind != "single" else ["a"], feats, y, 7, {"C": 0.1}, 0, {})
        p = fs.predict_proba(feats)
        assert p.shape == (n, 7) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert (fs.predict_proba(feats).argmax(1) == y).mean() > 0.9  # lr on separable fake data


def test_meta_handles_missing_class_in_training_fold():
    rng = np.random.default_rng(4)
    y = np.array([0, 1, 2, 3] * 20)
    X = rng.normal(size=(80, 8)) + np.eye(4)[y] @ rng.normal(size=(4, 8)) * 3
    feats = {"a": {"emb": X.astype(np.float32), "logits": np.zeros((80, 7), np.float32)}}
    fs = fit_system("lr", "lr", ["a"], feats, y, 7, {"C": 0.1}, 0, {})
    assert fs.predict_proba(feats).shape == (80, 7)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
