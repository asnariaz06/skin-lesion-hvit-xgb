"""Explainability for the backbones.

* attention_rollout  - ViT / BEiT (Abnar & Zuidema, 2020). Needs attention weights, so timm's fused attention
                       kernel is switched off temporarily.
* grad_cam           - Swin (and any model with a spatial feature map). Plain Grad-CAM, hooked on the last stage.
* The stacked XGBoost model is explained separately (scripts/7_explain.py) with exact TreeSHAP contributions
  aggregated per backbone.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _to_unit(cam: torch.Tensor, size: int) -> np.ndarray:
    cam = cam[None, None].float()
    cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy()


@torch.no_grad()
def attention_rollout(model, x: torch.Tensor) -> np.ndarray:
    """x: (1,3,H,W). Returns an (H,H) map in [0,1] of CLS-to-patch attention flow."""
    mats, hooks, restore = [], [], []
    for blk in model.blocks:
        attn = blk.attn
        if hasattr(attn, "fused_attn"):
            restore.append((attn, attn.fused_attn))
            attn.fused_attn = False
        hooks.append(attn.attn_drop.register_forward_hook(lambda m, i, o: mats.append(o.detach())))
    try:
        model(x)
    finally:
        for h in hooks:
            h.remove()
        for attn, val in restore:
            attn.fused_attn = val
    n = mats[0].shape[-1]
    eye = torch.eye(n, device=x.device)
    roll = eye.clone()
    for a in mats:
        a = a.mean(1)[0] + eye
        a = a / a.sum(-1, keepdim=True)
        roll = a @ roll
    prefix = getattr(model, "num_prefix_tokens", 1)
    patch = roll[0, prefix:]
    s = int(math.sqrt(patch.numel()))
    return _to_unit(patch.reshape(s, s), x.shape[-1])


def grad_cam(model, x: torch.Tensor, target_layer, class_idx: int | None = None) -> np.ndarray:
    store = {}

    def fwd(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    h = target_layer.register_forward_hook(fwd)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x.requires_grad_(False))
            c = int(logits.argmax(1)) if class_idx is None else class_idx
            logits[0, c].backward()
    finally:
        h.remove()
    act, grad = store["act"][0].detach(), store["grad"][0].detach()
    if act.ndim == 2:  # (tokens, C) -> square map
        s = int(math.sqrt(act.shape[0]))
        act, grad = act.reshape(s, s, -1), grad.reshape(s, s, -1)
    weights = grad.mean(dim=(0, 1))
    cam = F.relu((act * weights).sum(-1))
    return _to_unit(cam, x.shape[-1])


def saliency_for(model, name: str, x: torch.Tensor) -> np.ndarray:
    """Pick the right method for the architecture."""
    if hasattr(model, "blocks") and hasattr(model.blocks[0], "attn"):
        return attention_rollout(model, x)
    if hasattr(model, "layers"):  # Swin stages
        return grad_cam(model, x, model.layers[-1])
    if hasattr(model, "conv_head"):  # EfficientNet
        return grad_cam(model, x, model.conv_head)
    raise ValueError(f"no saliency method for {name}")
