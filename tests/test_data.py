import pytest

from src.data import dataset_statistics, get_dataset


def test_unknown_dataset():
    with pytest.raises(ValueError):
        get_dataset("nope")


@pytest.mark.network
def test_cora_stats(tmp_path):
    s = dataset_statistics(get_dataset("cora", str(tmp_path)))
    assert (s["nodes"], s["features"], s["classes"]) == (2708, 1433, 7)
    assert (s["train"], s["val"], s["test"]) == (140, 500, 1000)


@pytest.mark.network
def test_run_cora_short(tmp_path):
    from src.train import run
    r = run(dict(dataset="cora", model="gat", seed=0, max_epochs=10, log=False, root=str(tmp_path)))
    assert 0 < r["test_metric"] <= 1


@pytest.mark.network
def test_citeseer_stats(tmp_path):
    s = dataset_statistics(get_dataset("citeseer", str(tmp_path)))
    assert (s["nodes"], s["classes"]) == (3327, 6)
