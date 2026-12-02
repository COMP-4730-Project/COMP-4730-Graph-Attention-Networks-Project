"""GCN and GAT models with paper configurations.

Every model's forward is forward(x, edge_index, return_attention=False) and returns
(logits, attentions). attentions is [] unless return_attention=True, then a list of
(edge_index, alpha) per attention layer. New models are added with @register_model
(see src/models_extra.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv

MODELS = {}


def register_model(name):
    def deco(fn):
        MODELS[name] = fn
        return fn
    return deco


class GCN(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64, num_layers=2, dropout=0.5):
        super().__init__()
        dims = [in_dim] + [hidden] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList(GCNConv(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = dropout

    def forward(self, x, edge_index, return_attention=False):
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, self.dropout, self.training)
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
        return x, []


class GAT(nn.Module):
    """2-layer GAT: `heads` concatenated heads (ELU), then `out_heads` averaged heads."""

    def __init__(self, in_dim, out_dim, hidden=8, heads=8, out_heads=1, dropout=0.6,
                 conv_cls=GATConv):
        super().__init__()
        self.dropout = dropout
        self.conv1 = conv_cls(in_dim, hidden, heads=heads, dropout=dropout)
        self.conv2 = conv_cls(hidden * heads, out_dim, heads=out_heads, concat=False,
                              dropout=dropout)

    def forward(self, x, edge_index, return_attention=False):
        atts = []
        x = F.dropout(x, self.dropout, self.training)
        if return_attention:
            x, a1 = self.conv1(x, edge_index, return_attention_weights=True)
            atts.append(a1)
        else:
            x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, self.dropout, self.training)
        if return_attention:
            x, a2 = self.conv2(x, edge_index, return_attention_weights=True)
            atts.append(a2)
        else:
            x = self.conv2(x, edge_index)
        return x, atts


class GATPPI(nn.Module):
    """3-layer GAT for PPI with linear skip connections on every layer."""

    def __init__(self, in_dim, out_dim, hidden=256, heads=4, out_heads=6, dropout=0.0,
                 conv_cls=GATConv):
        super().__init__()
        self.conv1 = conv_cls(in_dim, hidden, heads=heads, dropout=dropout)
        self.conv2 = conv_cls(hidden * heads, hidden, heads=heads, dropout=dropout)
        self.conv3 = conv_cls(hidden * heads, out_dim, heads=out_heads, concat=False,
                              dropout=dropout)
        self.lin1 = nn.Linear(in_dim, hidden * heads)
        self.lin2 = nn.Linear(hidden * heads, hidden * heads)
        self.lin3 = nn.Linear(hidden * heads, out_dim)

    def forward(self, x, edge_index, return_attention=False):
        atts = []
        h = x
        for conv, lin, last in ((self.conv1, self.lin1, False), (self.conv2, self.lin2, False),
                                (self.conv3, self.lin3, True)):
            if return_attention:
                out, a = conv(h, edge_index, return_attention_weights=True)
                atts.append(a)
            else:
                out = conv(h, edge_index)
            h = out + lin(h)
            if not last:
                h = F.elu(h)
        return h, atts


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@register_model("gcn")
def _build_gcn(in_dim, out_dim, cfg):
    return GCN(in_dim, out_dim, cfg.get("hidden", 64), cfg.get("num_layers", 2),
               cfg.get("dropout", 0.5))


@register_model("gat")
def _build_gat(in_dim, out_dim, cfg):
    kw = dict(hidden=cfg.get("hidden", 8), heads=cfg.get("heads", 8),
              out_heads=cfg.get("out_heads", 1), dropout=cfg.get("dropout", 0.6))
    if cfg.get("task") == "inductive":
        return GATPPI(in_dim, out_dim, **kw)
    return GAT(in_dim, out_dim, **kw)


def build_model(name, in_dim, out_dim, cfg):
    if name not in MODELS:
        import src.models_extra  # noqa: F401  (registers extra models if present)
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Known: {sorted(MODELS)}")
    return MODELS[name](in_dim, out_dim, cfg)
