"""Training / evaluation loop.  Entry points: run(cfg) and the CLI (python -m src.train)."""
import argparse
import copy
import time

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader

from src.data import get_dataset
from src.models import build_model, count_params
from src.utils import (append_result, config_id, get_default_config, get_device,
                       parse_seeds, set_seed, ROOT)

from analysis.entropy import penalty

_CACHE = {}


class EarlyStopper:
    """Early stopping as in the GAT paper: the counter resets when validation
    accuracy did not decrease OR validation loss did not increase; the model is
    saved only when BOTH improve."""

    def __init__(self, patience):
        self.patience, self.best_acc, self.best_loss = patience, -1.0, float("inf")
        self.counter, self.best_epoch, self.state, self.best_val = 0, 0, None, 0.0

    def step(self, epoch, val_acc, val_loss, model):
        either = val_acc >= self.best_acc or val_loss <= self.best_loss
        both = val_acc >= self.best_acc and val_loss <= self.best_loss
        if both:
            self.state = copy.deepcopy(model.state_dict())
            self.best_epoch, self.best_val = epoch, val_acc
        self.best_acc = max(self.best_acc, val_acc)
        self.best_loss = min(self.best_loss, val_loss)
        self.counter = 0 if either else self.counter + 1
        return self.counter >= self.patience


def _dataset(name, root, seed=0):
    from src.data_extra import EXTRA

    # Extra datasets have seed-dependent splits
    if name in EXTRA:
        return get_dataset(name, root, seed)

    # Original datasets use the existing cache
    key = (name, str(root))

    if key not in _CACHE:
        _CACHE[key] = get_dataset(name, root)

    return _CACHE[key]


@torch.no_grad()
def evaluate_transductive(model, data, mask):
    model.eval()
    out, _ = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[mask], data.y[mask]).item()
    acc = (out[mask].argmax(1) == data.y[mask]).float().mean().item()
    return acc, loss


def train_transductive(model, data, cfg, device):
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    stopper = EarlyStopper(cfg["patience"])
    for epoch in range(cfg["max_epochs"]):
        model.train()
        opt.zero_grad()
        out, _ = model(data.x, data.edge_index)
        
        loss = F.cross_entropy(
            out[data.train_mask],
            data.y[data.train_mask]
        )
        # Apply entropy regularization only to Entropy-GAT
        if (
            cfg.get("model") == "gat_entropy"
            and cfg.get("lam", 0) != 0
        ):
            # Disable dropout during attention extraction
            model.eval()

            _, attentions = model(
                data.x,
                data.edge_index,
                return_attention=True
            )

            model.train()

            # Calculate the entropy regularization term
            entropy_loss = penalty(
                attentions,
                data.num_nodes
            )

            loss = loss + cfg["lam"] * entropy_loss

        loss.backward()
        opt.step()
        va, vl = evaluate_transductive(model, data, data.val_mask)
        if stopper.step(epoch, va, vl, model):
            break
    if stopper.state is not None:
        model.load_state_dict(stopper.state)
    test_acc, _ = evaluate_transductive(model, data, data.test_mask)
    return stopper.best_val, test_acc, stopper.best_epoch


@torch.no_grad()
def evaluate_inductive(model, loader, device):
    """Micro-F1 (logit > 0 means positive) and BCE loss over all graphs in loader."""
    model.eval()
    ys, ps, tot, n = [], [], 0.0, 0
    for b in loader:
        b = b.to(device)
        out, _ = model(b.x, b.edge_index)
        tot += F.binary_cross_entropy_with_logits(out, b.y).item() * b.y.numel()
        n += b.y.numel()
        ys.append(b.y.cpu())
        ps.append((out > 0).long().cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return f1_score(y, p, average="micro"), tot / max(n, 1)


def train_inductive(model, ds, cfg, device):
    bs = cfg.get("batch_size", 2)
    tr = DataLoader(ds["train"], batch_size=bs, shuffle=True)
    va = DataLoader(ds["val"], batch_size=bs)
    te = DataLoader(ds["test"], batch_size=bs)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    stopper = EarlyStopper(cfg["patience"])
    for epoch in range(cfg["max_epochs"]):
        model.train()
        for b in tr:
            b = b.to(device)
            opt.zero_grad()
            out, _ = model(b.x, b.edge_index)
            F.binary_cross_entropy_with_logits(out, b.y).backward()
            opt.step()
        f1, vl = evaluate_inductive(model, va, device)
        if stopper.step(epoch, f1, vl, model):
            break
    if stopper.state is not None:
        model.load_state_dict(stopper.state)
    test_f1, _ = evaluate_inductive(model, te, device)
    return stopper.best_val, test_f1, stopper.best_epoch


def run(cfg):
    """Train one model on one dataset with one seed. Returns a result dict (one results.csv row).

    cfg keys: dataset, model (required); seed, log (default True), results_path, root,
    device, return_model, plus any hyper-parameter overriding configs/default_configs.json.
    """
    cfg = dict(cfg)
    dataset, model_name = cfg["dataset"].lower(), cfg["model"].lower()
    full = get_default_config(dataset, model_name)
    full.update({k: v for k, v in cfg.items()})
    cfg = full
    seed = int(cfg.get("seed", 0))
    root = cfg.get("root", ROOT / "data")
    device = get_device(cfg.get("device", "auto"))
    set_seed(seed)
    ds = _dataset(dataset, root, seed)
    cfg["task"] = ds["kind"]
    model = build_model(model_name, ds["num_features"], ds["num_classes"], cfg).to(device)
    t0 = time.time()
    if ds["kind"] == "transductive":
        data = ds["data"].to(device)
        val, test, best_epoch = train_transductive(model, data, cfg, device)
    else:
        val, test, best_epoch = train_inductive(model, ds, cfg, device)
    row = dict(dataset=dataset, model=model_name, seed=seed,
               config_id=config_id(dataset, model_name, cfg),
               val_metric=round(float(val), 5), test_metric=round(float(test), 5),
               best_epoch=int(best_epoch), train_time_s=round(time.time() - t0, 2),
               params=count_params(model))
    if cfg.get("log", True):
        append_result(row, cfg.get("results_path", ROOT / "results" / "results.csv"))
    if cfg.get("return_model"):
        row["model_obj"] = model
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description="Train/evaluate GCN, GAT (and Linh's models).")
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seeds", default="0")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--results-path", default=None)
    p.add_argument("--override", nargs="*", default=[], help="key=value hyper-parameter overrides")
    a = p.parse_args(argv)
    over = {}
    for kv in a.override:
        k, v = kv.split("=", 1)
        try:
            over[k] = float(v) if "." in v or "e" in v.lower() else int(v)
        except ValueError:
            over[k] = v
    for s in parse_seeds(a.seeds):
        cfg = dict(dataset=a.dataset, model=a.model, seed=s, log=not a.no_log, **over)
        if a.results_path:
            cfg["results_path"] = a.results_path
        r = run(cfg)
        print(f"{r['dataset']} {r['model']} seed={s} val={r['val_metric']:.4f} "
              f"test={r['test_metric']:.4f} epoch={r['best_epoch']} time={r['train_time_s']}s")


if __name__ == "__main__":
    main()
