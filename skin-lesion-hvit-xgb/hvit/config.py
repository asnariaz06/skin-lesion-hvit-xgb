"""YAML config loading with CLI overrides and shared path helpers."""
from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path, overrides=None):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"--set expects KEY=VALUE, got: {ov}")
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def add_common_args(parser):
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config file")
    parser.add_argument("--seed", type=int, default=None, help="overrides cfg['seed'] (split + training)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. train.epochs=5 data.num_workers=0")
    return parser


def get_cfg(args):
    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    return cfg


def run_dir(cfg) -> Path:
    d = Path(cfg["paths"]["outputs"]) / f"seed{cfg['seed']}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def split_path(cfg) -> Path:
    d = Path(cfg["paths"]["split_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d / f"split_seed{cfg['seed']}.csv"
