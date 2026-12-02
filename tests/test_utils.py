import pandas as pd

from src.utils import (append_result, config_id, family, get_default_config, hyperparams,
                       parse_seeds, set_seed)
import torch


def test_parse_seeds():
    assert parse_seeds("0-3") == [0, 1, 2, 3]
    assert parse_seeds("0,3,5") == [0, 3, 5]
    assert parse_seeds("7") == [7]


def test_set_seed_reproducible():
    set_seed(1); a = torch.rand(3)
    set_seed(1); b = torch.rand(3)
    assert torch.equal(a, b)


def test_config_id_ignores_seed_and_depends_on_hp():
    c = get_default_config("cora", "gat")
    assert config_id("cora", "gat", dict(c, seed=1)) == config_id("cora", "gat", dict(c, seed=2))
    assert config_id("cora", "gat", c) != config_id("cora", "gat", dict(c, lr=0.1))
    assert config_id("cora", "gat", c) != config_id("cora", "gcn", c)


def test_family_and_defaults():
    assert family("gatv2") == "gat" and family("gcn") == "gcn"
    c = get_default_config("pubmed", "gat")
    assert c["out_heads"] == 8 and c["lr"] == 0.01 and c["weight_decay"] == 0.001
    assert get_default_config("cora", "gatv2") == get_default_config("cora", "gat")
    assert "seed" not in hyperparams(c)


def test_append_result(tmp_path):
    p = tmp_path / "r.csv"
    row = dict(dataset="cora", model="gat", seed=0, config_id="x", val_metric=.8,
               test_metric=.8, best_epoch=3, train_time_s=1.0, params=10)
    append_result(row, p); append_result(row, p)
    df = pd.read_csv(p)
    assert len(df) == 2 and list(df.columns)[0] == "dataset"
    assert "\r" not in p.read_text()
