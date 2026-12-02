"""Random-search hyper-parameter tuning. Selection uses VALIDATION accuracy only."""
import argparse
import itertools
import json
import random
from pathlib import Path

import pandas as pd

from src.train import run
from src.utils import (CONFIG_DIR, ROOT, family, get_default_config, hyperparams,
                       config_id, load_json, parse_seeds)


def sample_configs(space, n, seed=12345):
    keys = sorted(space)
    grid = [dict(zip(keys, v)) for v in itertools.product(*(space[k] for k in keys))]
    rng = random.Random(seed)
    rng.shuffle(grid)
    return grid[:n]


def run_search(dataset, model, n_configs=20, seeds=(0, 1, 2), final_seeds=range(10),
               max_epochs=None, root=None, results_dir=None, configs_dir=None,
               results_path=None, space_path=None, verbose=True):
    results_dir = Path(results_dir or ROOT / "results")
    configs_dir = Path(configs_dir or CONFIG_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_path or results_dir / "results.csv"
    space = load_json(space_path or CONFIG_DIR / "search_space.json")[family(model)]
    tune_csv = results_dir / f"tuning_{dataset}_{model}.csv"
    done = pd.read_csv(tune_csv) if tune_csv.exists() else pd.DataFrame(
        columns=["config_id", "seed", "val_metric", "test_metric"])
    rows = done.to_dict("records")
    base = get_default_config(dataset, model)
    if max_epochs:
        base["max_epochs"] = max_epochs  # keeps config_id consistent with the final runs
    for i, hp in enumerate(sample_configs(space, n_configs)):
        cfg = dict(base, **hp)
        cid = config_id(dataset, model, cfg)
        for s in seeds:
            if ((done["config_id"] == cid) & (done["seed"] == s)).any():
                continue  # resume support
            kw = dict(cfg, dataset=dataset, model=model, seed=s, log=False)
            if max_epochs:
                kw["max_epochs"] = max_epochs
            if root:
                kw["root"] = root
            r = run(kw)
            rec = dict(config_id=cid, seed=s, val_metric=r["val_metric"],
                       test_metric=r["test_metric"], **hp)
            rows.append(rec)
            pd.DataFrame(rows).to_csv(tune_csv, index=False, lineterminator="\n")
            if verbose:
                print(f"[{i + 1}/{n_configs}] {hp} seed={s} val={r['val_metric']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    best_id = df.groupby("config_id")["val_metric"].mean().idxmax()  # validation only
    best_hp = {k: df[df.config_id == best_id].iloc[0][k] for k in space}
    best_hp = {k: (v.item() if hasattr(v, "item") else v) for k, v in best_hp.items()}
    best = dict(base, **best_hp)
    with open(configs_dir / f"best_{dataset}_{model}.json", "w") as f:
        json.dump(dict(hyperparams(best), config_id=config_id(dataset, model, best)), f, indent=2)
    for s in final_seeds:
        kw = dict(best, dataset=dataset, model=model, seed=s, results_path=str(results_path))
        if max_epochs:
            kw["max_epochs"] = max_epochs
        if root:
            kw["root"] = root
        r = run(kw)
        if verbose:
            print(f"final seed={s} test={r['test_metric']:.4f}", flush=True)
    return best


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--n-configs", type=int, default=20)
    p.add_argument("--seeds", default="0-2")
    p.add_argument("--final-seeds", default="0-9")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--root", default=None)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--configs-dir", default=None)
    a = p.parse_args(argv)
    if a.quick:
        a.n_configs, a.seeds, a.final_seeds, a.max_epochs = 2, "0", "0,1", 30
    run_search(a.dataset, a.model, a.n_configs, parse_seeds(a.seeds), parse_seeds(a.final_seeds),
               a.max_epochs, a.root, a.results_dir, a.configs_dir)


if __name__ == "__main__":
    main()
