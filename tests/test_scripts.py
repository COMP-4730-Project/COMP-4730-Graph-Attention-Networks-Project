import pandas as pd

from scripts.make_report_numbers import build
from scripts.make_tables import build_tables
from src.utils import append_result, config_id, get_default_config


def _fill(tmp_path):
    cid = config_id("cora", "gat", get_default_config("cora", "gat"))
    for s, acc in enumerate([0.82, 0.84]):
        append_result(dict(dataset="cora", model="gat", seed=s, config_id=cid, val_metric=.8,
                           test_metric=acc, best_epoch=1, train_time_s=1, params=1),
                      tmp_path / "results.csv")
    return cid


def test_tables_and_numbers(tmp_path):
    _fill(tmp_path)
    repro, main = build_tables(tmp_path, tmp_path)
    row = [r for r in repro if r["dataset"] == "cora" and r["model"] == "gat"][0]
    assert row["ours"].startswith("83.0") and row["diff"] == 0.0 and row["n_seeds"] == 2
    assert [r for r in repro if r["dataset"] == "pubmed"][0]["ours"] == "n/a"
    build(tmp_path, tmp_path, tmp_path / "numbers.tex")
    t = (tmp_path / "numbers.tex").read_text()
    assert "\\newcommand{\\GatCoraRepro}{83.0}" in t and "\\GatCoraPaper}{83.0}" in t
    assert "n/a" in t


def test_last_row_per_seed_wins(tmp_path):
    cid = _fill(tmp_path)
    append_result(dict(dataset="cora", model="gat", seed=0, config_id=cid, val_metric=.8,
                       test_metric=0.90, best_epoch=1, train_time_s=1, params=1),
                  tmp_path / "results.csv")
    repro, _ = build_tables(tmp_path, tmp_path)
    assert [r for r in repro if r["dataset"] == "cora" and r["model"] == "gat"][0]["ours"].startswith("87.0")
