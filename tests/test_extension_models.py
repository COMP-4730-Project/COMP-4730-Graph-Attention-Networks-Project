
import pytest
import torch

from src.models import build_model, count_params
from tests.helpers import make_graph

from analysis.attention import get_attention
from analysis.entropy import node_entropy


@pytest.mark.parametrize(
    "name",
    ["gatv2", "constgat"]
)
def test_model_shape(name):
    data = make_graph()

    cfg = {
        "hidden": 4,
        "heads": 2,
        "out_heads": 1,
        "dropout": 0.1
    }

    model = build_model(
        name,
        8,
        3,
        cfg
    )

    logits, attentions = get_attention(
        model,
        data
    )

    assert logits.shape == (data.num_nodes, 3)
    assert len(attentions) == 2
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "name",
    ["gatv2", "constgat"]
)
def test_attention_heads(name):
    data = make_graph()

    cfg = {
        "hidden": 4,
        "heads": 4,
        "out_heads": 2
    }

    model = build_model(
        name,
        8,
        3,
        cfg
    )

    _, attentions = get_attention(
        model,
        data
    )

    _, alpha1 = attentions[0]
    _, alpha2 = attentions[1]

    assert alpha1.shape[1] == 4
    assert alpha2.shape[1] == 2


def test_constgat_uniform_attention():
    data = make_graph()

    model = build_model(
        "constgat",
        8,
        3,
        {
            "hidden": 4,
            "heads": 2
        }
    )

    _, attentions = get_attention(
        model,
        data
    )

    for edge_index, alpha in attentions:

        destination = edge_index[1]

        degree = torch.bincount(
            destination,
            minlength=data.num_nodes
        )

        expected = (
            degree[destination]
            .to(alpha.dtype)
            .reciprocal()
            .unsqueeze(1)
            .expand_as(alpha)
        )

        assert torch.allclose(
            alpha,
            expected,
            atol=1e-6
        )


def test_constgat_entropy():
    data = make_graph()

    model = build_model(
        "constgat",
        8,
        3,
        {
            "hidden": 4,
            "heads": 2
        }
    )

    _, attentions = get_attention(
        model,
        data
    )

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


@pytest.mark.parametrize(
    "name",
    ["gatv2", "constgat"]
)
def test_backward(name):
    data = make_graph()

    model = build_model(
        name,
        8,
        3,
        {
            "hidden": 4,
            "heads": 2,
            "dropout": 0.1
        }
    )

    model.train()

    logits, _ = model(
        data.x,
        data.edge_index
    )

    loss = logits.square().mean()

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize(
    "name",
    ["gatv2", "constgat"]
)
def test_inductive_model(name):
    data = make_graph(f=6)

    cfg = {
        "task": "inductive",
        "hidden": 4,
        "heads": 2,
        "out_heads": 2,
        "dropout": 0.0
    }

    model = build_model(
        name,
        6,
        5,
        cfg
    )

    logits, attentions = get_attention(
        model,
        data
    )

    assert logits.shape == (data.num_nodes, 5)
    assert len(attentions) == 3
    assert torch.isfinite(logits).all()


def test_parameter_count():
    cfg = {
        "hidden": 8,
        "heads": 8,
        "out_heads": 1,
        "dropout": 0.6
    }

    gat = build_model("gat", 8, 3, cfg)

    constgat = build_model(
        "constgat",
        8,
        3,
        cfg
    )

    assert count_params(constgat) < count_params(gat)


def test_entropy_model_registration():
    model = build_model(
        "gat_entropy",
        8,
        3,
        {
            "hidden": 4,
            "heads": 2
        }
    )

    data = make_graph()

    logits, attentions = get_attention(
        model,
        data
    )

    assert logits.shape == (data.num_nodes, 3)
    assert len(attentions) == 2
