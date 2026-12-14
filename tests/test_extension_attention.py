
import pytest
import torch

from torch_geometric.data import Data
from src.models import GAT, GCN
from analysis.attention import get_attention


def make_test_graph():
    torch.manual_seed(0)

    x = torch.rand(4, 8)

    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 0],
        [1, 0, 2, 1, 3, 2, 0, 3]
    ], dtype=torch.long)

    return Data(x=x, edge_index=edge_index)


def test_attention_extraction():
    data = make_test_graph()

    model = GAT(
        in_dim=8,
        out_dim=3,
        hidden=4,
        heads=2,
        out_heads=1,
        dropout=0.6
    )

    logits, attentions = get_attention(model, data)

    assert logits.shape == (4, 3)
    assert len(attentions) == 2
    assert torch.isfinite(logits).all()


def test_attention_heads():
    data = make_test_graph()

    model = GAT(
        in_dim=8,
        out_dim=3,
        hidden=4,
        heads=2,
        out_heads=1
    )

    _, attentions = get_attention(model, data)

    _, alpha1 = attentions[0]
    _, alpha2 = attentions[1]

    assert alpha1.shape[1] == 2
    assert alpha2.shape[1] == 1


def test_attention_probability():
    data = make_test_graph()

    model = GAT(
        in_dim=8,
        out_dim=3,
        hidden=4,
        heads=2
    )

    _, attentions = get_attention(model, data)

    for edge_index, alpha in attentions:
        destination = edge_index[1]

        sums = alpha.new_zeros(
            (data.num_nodes, alpha.size(1))
        )

        sums = sums.index_add(
            0, destination, alpha
        )

        assert (alpha >= 0).all()

        assert torch.allclose(
            sums,
            torch.ones_like(sums),
            atol=1e-5
        )


def test_attention_reproducibility():
    data = make_test_graph()

    model = GAT(
        in_dim=8,
        out_dim=3,
        hidden=4,
        heads=2,
        dropout=0.6
    )

    logits1, attentions1 = get_attention(model, data)
    logits2, attentions2 = get_attention(model, data)

    assert torch.allclose(logits1, logits2)

    for (_, alpha1), (_, alpha2) in zip(
        attentions1, attentions2
    ):
        assert torch.allclose(alpha1, alpha2)


def test_model_without_attention():
    data = make_test_graph()

    model = GCN(
        in_dim=8,
        out_dim=3
    )

    with pytest.raises(ValueError):
        get_attention(model, data)
