
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATv2Conv, MessagePassing
from torch_geometric.utils import add_self_loops, remove_self_loops

from src.models import GAT, GATPPI, register_model


class ConstGATConv(MessagePassing):
    """
    Graph attention layer with uniform attention weights.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        heads=1,
        concat=True,
        dropout=0.0
    ):
        super().__init__(aggr="add", node_dim=0)

        self.heads = heads
        self.out_channels = out_channels
        self.concat = concat
        self.dropout = dropout

        # Linear transformation for multiple heads
        self.lin = nn.Linear(
            in_channels,
            heads * out_channels,
            bias=False
        )

        if concat:
            bias_size = heads * out_channels
        else:
            bias_size = out_channels

        self.bias = nn.Parameter(
            torch.zeros(bias_size)
        )

        nn.init.xavier_uniform_(self.lin.weight)

    def forward(
        self,
        x,
        edge_index,
        return_attention_weights=None
    ):
        num_nodes = x.size(0)

        # Add exactly one self-loop to every node
        edge_index, _ = remove_self_loops(edge_index)

        edge_index, _ = add_self_loops(
            edge_index,
            num_nodes=num_nodes
        )

        # Transform node features
        z = self.lin(x).reshape(
            num_nodes,
            self.heads,
            self.out_channels
        )

        destination = edge_index[1]

        # Count incoming edges
        degree = torch.bincount(
            destination,
            minlength=num_nodes
        )

        # Assign equal attention to all neighbors
        alpha = (
            degree[destination]
            .to(z.dtype)
            .reciprocal()
        )

        alpha = alpha.unsqueeze(1).expand(
            -1,
            self.heads
        )

        # Apply attention dropout during training
        dropped_alpha = F.dropout(
            alpha,
            p=self.dropout,
            training=self.training
        )

        # Aggregate neighboring node features
        out = self.propagate(
            edge_index,
            x=z,
            alpha=dropped_alpha,
            size=(num_nodes, num_nodes)
        )

        # Combine attention heads
        if self.concat:
            out = out.reshape(num_nodes, -1)
        else:
            out = out.mean(dim=1)

        out = out + self.bias

        if return_attention_weights is True:
            return out, (edge_index, alpha)

        return out

    def message(self, x_j, alpha):
        return x_j * alpha.unsqueeze(-1)


def build_variant(in_dim, out_dim, cfg, conv_cls=None):
    """
    Reuse the existing GAT architecture with
    a different attention layer.
    """

    if cfg.get("task") == "inductive":
        model_class = GATPPI
    else:
        model_class = GAT

    kwargs = {
        "hidden": cfg.get("hidden", 8),
        "heads": cfg.get("heads", 8),
        "out_heads": cfg.get("out_heads", 1),
        "dropout": cfg.get("dropout", 0.6)
    }

    if conv_cls is not None:
        kwargs["conv_cls"] = conv_cls

    return model_class(
        in_dim,
        out_dim,
        **kwargs
    )


@register_model("gatv2")
def build_gatv2(in_dim, out_dim, cfg):
    return build_variant(
        in_dim,
        out_dim,
        cfg,
        GATv2Conv
    )


@register_model("constgat")
def build_constgat(in_dim, out_dim, cfg):
    return build_variant(
        in_dim,
        out_dim,
        cfg,
        ConstGATConv
    )


@register_model("gat_entropy")
def build_entropy_gat(in_dim, out_dim, cfg):
    return build_variant(
        in_dim,
        out_dim,
        cfg
    )
