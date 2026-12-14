
import pytest
import torch
import torch.nn.functional as F

from torch_geometric.data import Data

from src.models import build_model
from analysis.entropy import penalty


def make_test_graph():
    torch.manual_seed(0)

    x = torch.rand(4, 8)

    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 0],
        [1, 0, 2, 1, 3, 2, 0, 3]
    ], dtype=torch.long)

    y = torch.tensor([0, 1, 2, 0])

    return Data(
        x=x,
        edge_index=edge_index,
        y=y
    )


def make_model():
    return build_model(
        "gat_entropy",
        8,
        3,
        {
            "hidden": 4,
            "heads": 2,
            "out_heads": 1,
            "dropout": 0.0
        }
    )


def test_penalty_range():
    data = make_test_graph()
    model = make_model()

    model.eval()

    _, attentions = model(
        data.x,
        data.edge_index,
        return_attention=True
    )

    entropy_loss = penalty(
        attentions,
        data.num_nodes
    )

    assert torch.isfinite(entropy_loss)
    assert 0 <= entropy_loss.item() <= 1.000001


def test_penalty_gradient():
    data = make_test_graph()
    model = make_model()

    model.eval()

    _, attentions = model(
        data.x,
        data.edge_index,
        return_attention=True
    )

    entropy_loss = penalty(
        attentions,
        data.num_nodes
    )

    entropy_loss.backward()

    grads = [
        p.grad for p in model.parameters()
        if p.grad is not None
    ]

    assert len(grads) > 0

    for grad in grads:
        assert torch.isfinite(grad).all()

    assert any(
        torch.any(grad.abs() > 0)
        for grad in grads
    )


@pytest.mark.parametrize(
    "lam",
    [-0.05, -0.01, 0.0, 0.01, 0.05]
)
def test_regularized_loss(lam):
    data = make_test_graph()
    model = make_model()

    model.eval()

    logits, attentions = model(
        data.x,
        data.edge_index,
        return_attention=True
    )

    classification_loss = F.cross_entropy(
        logits,
        data.y
    )

    entropy_loss = penalty(
        attentions,
        data.num_nodes
    )

    loss = (
        classification_loss
        + lam * entropy_loss
    )

    assert torch.isfinite(loss)

    if lam == 0:
        assert torch.allclose(
            loss,
            classification_loss
        )

    elif lam > 0:
        assert loss >= classification_loss

    else:
        assert loss <= classification_loss

    loss.backward()

    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(
                parameter.grad
            ).all()
