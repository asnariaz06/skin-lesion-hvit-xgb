"""timm backbone helpers: creation, normalisation stats, embedding extraction, checkpoint loading."""
from __future__ import annotations

import numpy as np
import timm
import torch


def create_model(timm_name: str, num_classes: int, pretrained: bool, drop_path: float = 0.0):
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes, drop_path_rate=drop_path)


def norm_stats(model):
    c = timm.data.resolve_data_config({}, model=model)
    return tuple(c["mean"]), tuple(c["std"])


def split_params(model):
    """(backbone_params, head_params) so the new classifier can use a larger learning rate."""
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head = [p for p in model.parameters() if id(p) in head_ids]
    body = [p for p in model.parameters() if id(p) not in head_ids]
    return body, head


@torch.no_grad()
def extract(model, loader, device, amp: bool = False):
    """Returns (embeddings, logits, labels). Embedding = penultimate (pre-classifier) feature vector."""
    model.eval()
    embs, logits, ys = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            f = model.forward_features(x)
            e = model.forward_head(f, pre_logits=True)
            l = model.forward_head(f)
        embs.append(e.float().cpu().numpy())
        logits.append(l.float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(embs), np.concatenate(logits), np.concatenate(ys)


def save_checkpoint(path, model, timm_name, classes):
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "timm_name": timm_name, "classes": list(classes)}, path)


def load_for_inference(path, timm_name, num_classes, device):
    model = create_model(timm_name, num_classes, pretrained=False)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()
