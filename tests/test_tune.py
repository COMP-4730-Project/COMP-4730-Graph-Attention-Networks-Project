import json

import pandas as pd

import src.tune as tune
from src.tune import sample_configs


def test_sample_configs_deterministic_and_unique():
    space = dict(a=[1, 2, 3], b=[0.1, 0.2])
    s1, s2 = sample_configs(space, 4), sample_configs(space, 4)
    assert s1 == s2 and len({json.dumps(c, sort_keys=True) for c in s1}) == 4
    assert len(sample_configs(space, 100)) == 6


def test_run_search_validation_only_and_resume(tmp_path, monkeypatch):
    calls = []

    def fake_run(cfg):
        calls.append(cfg)
        # config quality is determined by dropout; test metric is deliberately anti-correlated
        val = 1.0 - cfg["dropout"]
        return dict(val_metric=val, test_metric=1 - val, dataset=cfg["dataset"],
                    model=cfg["model"], seed=cfg["seed"], config_id="x", best_epoch=1,
                    train_time_s=0, params=1)

    monkeypatch.setattr(tune, "run", fake_run)
    kw = dict(dataset="cora", model="gat", n_configs=5, seeds=(0, 1), final_seeds=[0],
              results_dir=tmp_path, configs_dir=tmp_path, verbose=False)
    best = tune.run_search(**kw)
    sampled = sample_configs(json.load(open(tune.CONFIG_DIR / "search_space.json"))["gat"], 5)
    assert best["dropout"] == min(c["dropout"] for c in sampled)  # picked by VALIDATION
    n = len(calls)
    tune.run_search(**kw)  # resume: tuning runs are skipped, only the final run repeats
    assert len(calls) == n + 1
    assert (tmp_path / "best_cora_gat.json").exists()
    assert len(pd.read_csv(tmp_path / "tuning_cora_gat.csv")) == 10
