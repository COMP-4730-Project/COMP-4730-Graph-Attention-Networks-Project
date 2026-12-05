
import torch

from torch_geometric.data import Data
from src.models import GAT

from analysis.attention import get_attention
from analysis.entropy import node_entropy


def test_gat_attention_entropy():

    torch.manual_seed(0)

    x = torch.rand(4, 8)

    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 0],
        [1, 0, 2, 1, 3, 2, 0, 3]
    ], dtype=torch.long)

    data = Data(
        x=x,
        edge_index=edge_index
    )

    model = GAT(
        in_dim=8,
        out_dim=3,
        hidden=4,
        heads=2,
        out_heads=1,
        dropout=0.6
    )

    _, attentions = get_attention(model, data)

    assert len(attentions) == 2

    for layer, (edges, alpha) in enumerate(
        attentions,
        start=1
    ):

        entropy, normalized, degree, valid = node_entropy(
            edges,
            alpha,
            data.num_nodes
        )

        assert valid.any()
        assert torch.isfinite(entropy).all()
        assert torch.isfinite(normalized).all()

        assert (normalized[valid] >= -1e-6).all()
        assert (normalized[valid] <= 1.0 + 1e-6).all()

        print(f"\nLayer {layer}")
        print(f"Attention heads: {alpha.size(1)}")

        print(
            "Mean normalized entropy:",
            normalized[valid].mean().item()
        )
