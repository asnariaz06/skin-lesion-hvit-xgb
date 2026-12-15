#!/usr/bin/env python
"""Fine-tune one backbone (or all) on the 'train' role, early-stop on 'val' macro-F1, then save embeddings
and logits for the val / meta / test roles.

  python scripts/3_train_models.py --model vit
  python scripts/3_train_models.py --model all --seed 7
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hvit.config import add_common_args, get_cfg, run_dir, split_path  # noqa: E402
from hvit.features import feature_path, save_features  # noqa: E402
from hvit.models import create_model, extract, norm_stats, save_checkpoint, split_params  # noqa: E402
from hvit.systems import class_weights  # noqa: E402
from hvit.torch_data import build_transform, make_loader  # noqa: E402
from hvit.utils import ensure_dir, get_device, get_logger, save_json, seed_everything  # noqa: E402


class FocalCE(nn.Module):
    def __init__(self, weight, gamma, label_smoothing):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma, self.ls = gamma, label_smoothing

    def forward(self, logits, y):
        ce_plain = F.cross_entropy(logits, y, reduction="none")
        pt = torch.exp(-ce_plain)
        ce_w = F.cross_entropy(logits, y, weight=self.weight, reduction="none", label_smoothing=self.ls)
        return ((1 - pt) ** self.gamma * ce_w).mean()


def make_loss(cfg_t, y_train, K, device):
    w = class_weights(y_train, K, cfg_t["class_weight_power"])
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    mode = cfg_t["imbalance"]
    if mode == "class_weighted_ce":
        return nn.CrossEntropyLoss(weight=w, label_smoothing=cfg_t["label_smoothing"])
    if mode == "focal":
        return FocalCE(w, cfg_t["focal_gamma"], cfg_t["label_smoothing"]).to(device)
    if mode in ("weighted_sampler", "none"):
        return nn.CrossEntropyLoss(label_smoothing=cfg_t["label_smoothing"])
    raise ValueError(f"unknown imbalance mode: {mode}")


@torch.no_grad()
def predict(model, loader, device, amp):
    _, logits, y = extract(model, loader, device, amp)
    return logits, y


def train_one(cfg, name, force=False):
    rd = run_dir(cfg)
    fpath = feature_path(rd, name)
    if fpath.exists() and not force:
        print(f"[{name}] features already exist ({fpath}); use --force to retrain")
        return
    log = get_logger(f"train_{name}", rd / "logs" / f"train_{name}.log")
    seed_everything(cfg["seed"])
    device = get_device()
    t, d = cfg["train"], cfg["data"]
    classes = cfg["classes"]
    K = len(classes)
    mcfg = cfg["models"][name]

    df = pd.read_csv(split_path(cfg))
    train_df, val_df = df[df.role == "train"], df[df.role == "val"]
    if t.get("max_train_samples"):
        train_df = train_df.sample(min(len(train_df), int(t["max_train_samples"])), random_state=cfg["seed"])
    log.info(f"[{name}] device={device} train={len(train_df)} val={len(val_df)} timm={mcfg['timm_name']}")

    model = create_model(mcfg["timm_name"], K, mcfg.get("pretrained", True), t["drop_path"]).to(device)
    mean, std = norm_stats(model)
    tf_train = build_transform(d["img_size"], mean, std, True)
    tf_eval = build_transform(d["img_size"], mean, std, False)

    sw = None
    if t["imbalance"] == "weighted_sampler":
        cw = class_weights(train_df.label.values, K, t["class_weight_power"])
        sw = cw[train_df.label.values]
    train_loader = make_loader(train_df, tf_train, t["batch_size"], True, d["num_workers"], sw)
    val_loader = make_loader(val_df, tf_eval, 2 * t["batch_size"], False, d["num_workers"])

    loss_fn = make_loss(t, train_df.label.values, K, device)
    body, head = split_params(model)
    opt = torch.optim.AdamW([{"params": body, "lr": t["lr_backbone"]}, {"params": head, "lr": t["lr_head"]}],
                            weight_decay=t["weight_decay"])
    steps = t["epochs"] * len(train_loader)
    warm = max(1, t["warmup_epochs"] * len(train_loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.01, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))))
    use_amp = bool(t["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            if t["grad_clip"]:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        logits, yv = predict(model, val_loader, device, use_amp)
        pred = logits.argmax(1)
        vf1 = f1_score(yv, pred, average="macro", labels=np.unique(yv), zero_division=0)
        vacc = float((pred == yv).mean())
        history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_macro_f1": vf1, "val_acc": vacc})
        log.info(f"[{name}] epoch {epoch:02d}/{t['epochs']} loss={tot / max(n, 1):.4f} "
                 f"val_macroF1={vf1:.4f} val_acc={vacc:.4f} ({time.time() - t0:.0f}s)")
        if vf1 > best_f1:
            best_f1, bad = vf1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= t["patience"]:
                log.info(f"[{name}] early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(ensure_dir(rd / "logs") / f"history_{name}.csv", index=False)
    roles = {}
    for role in ("val", "meta", "test"):
        sub = df[df.role == role]
        loader = make_loader(sub, tf_eval, 2 * t["batch_size"], False, d["num_workers"])
        emb, lg, y = extract(model, loader, device, use_amp)
        roles[role] = {"ids": sub.image_id.values.astype(str), "y": y, "emb": emb.astype(np.float32),
                       "logits": lg.astype(np.float32)}
    save_features(fpath, roles)
    if t["save_checkpoints"]:
        save_checkpoint(ensure_dir(rd / "checkpoints") / f"{name}.pt", model, mcfg["timm_name"], classes)
    save_json({"model": name, "timm_name": mcfg["timm_name"], "best_val_macro_f1": best_f1,
               "epochs_run": len(history), "mean": mean, "std": std}, rd / "logs" / f"summary_{name}.json")
    log.info(f"[{name}] done. best val macro-F1 = {best_f1:.4f} -> {fpath}")


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--model", required=True, help="a key of 'models' in the config, or 'all'")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = get_cfg(args)
    names = list(cfg["models"]) if args.model == "all" else [args.model]
    for n in names:
        if n not in cfg["models"]:
            raise SystemExit(f"unknown model '{n}'. Available: {list(cfg['models'])}")
        train_one(cfg, n, args.force)


if __name__ == "__main__":
    main()
