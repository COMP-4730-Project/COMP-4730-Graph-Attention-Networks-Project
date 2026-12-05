
import pytest
import torch
import math

from src.train import run
from src.data import get_dataset
from src.utils import get_default_config

from analysis.attention import get_attention
from analysis.entropy import node_entropy


@pytest.mark.parametrize(
    "name",
    ["gatv2", "constgat"]
)
def test_extension_config(name):
    cfg = get_default_config(
        "amazon_photo",
        name
    )

    assert "lr" in cfg
    assert "hidden" in cfg
    assert "heads" in cfg
    assert "max_epochs" in cfg


@pytest.mark.parametrize(
    "name",
    ["gatv2", "constgat"]
)
def test_training_on_cora(name):

    cfg = {
        "dataset": "cora",
        "model": name,
        "seed": 0,
        "device": "cpu",
        "max_epochs": 3,
        "patience": 3,
        "hidden": 4,
        "heads": 2,
        "log": False
    }

    result = run(cfg)

    assert result["dataset"] == "cora"
    assert result["model"] == name

    assert 0 <= result["val_metric"] <= 1
    assert 0 <= result["test_metric"] <= 1

    assert result["params"] > 0
    assert math.isfinite(result["train_time_s"])


def test_extra_dataset_training():

    cfg = {
        "dataset": "amazon_photo",
        "model": "gatv2",
        "seed": 0,
        "device": "cpu",
        "max_epochs": 3,
        "patience": 3,
        "hidden": 4,
        "heads": 2,
        "log": False
    }

    result = run(cfg)

    assert result["dataset"] == "amazon_photo"
    assert result["model"] == "gatv2"

    assert 0 <= result["test_metric"] <= 1


def test_trained_model_entropy():

    cfg = {
        "dataset": "cora",
        "model": "constgat",
        "seed": 0,
        "device": "cpu",
        "max_epochs": 3,
        "patience": 3,
        "hidden": 4,
        "heads": 2,
        "return_model": True,
        "log": False
    }

    result = run(cfg)

    model = result["model_obj"]

    data = get_dataset(
        "cora",
        seed=0
    )["data"]

    logits, attentions = get_attention(
        model,
        data
    )

    assert torch.isfinite(logits).all()

    for edge_index, alpha in attentions:

        _, normalized, _, valid = node_entropy(
            edge_index,
            alpha,
            data.num_nodes
        )

        assert valid.any()

        assert torch.allclose(
            normalized[valid],
            torch.ones_like(normalized[valid]),
            atol=1e-5
        )
