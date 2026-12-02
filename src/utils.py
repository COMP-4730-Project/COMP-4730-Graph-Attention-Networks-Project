"""Shared helpers: seeds, configs, config ids, result logging."""
import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
RESULT_COLUMNS = ["dataset", "model", "seed", "config_id", "val_metric",
                  "test_metric", "best_epoch", "train_time_s", "params"]
HYPER_KEYS = ["hidden", "heads", "out_heads", "dropout", "lr", "weight_decay",
              "num_layers", "max_epochs", "patience", "batch_size", "lam"]
GAT_FAMILY = {"gat", "gatv2", "constgat", "gat_entropy"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def family(model):
    """Models of the GAT family share the 'gat' defaults and search space."""
    return "gat" if model in GAT_FAMILY else model


def get_default_config(dataset, model, config_dir=None):
    d = load_json(Path(config_dir or CONFIG_DIR) / "default_configs.json")
    cfg = dict(d.get("_common", {}))
    cfg.update(d[dataset][family(model)])
    return cfg


def hyperparams(cfg):
    return {k: cfg[k] for k in HYPER_KEYS if k in cfg}


def config_id(dataset, model, cfg):
    blob = json.dumps({"dataset": dataset, "model": model, "hp": hyperparams(cfg)},
                      sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()[:10]


def append_result(row, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RESULT_COLUMNS})


def parse_seeds(s):
    """'0-9' -> [0..9]; '0,3,5' -> [0,3,5]."""
    s = str(s).strip()
    if "-" in s and "," not in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",") if x != ""]
