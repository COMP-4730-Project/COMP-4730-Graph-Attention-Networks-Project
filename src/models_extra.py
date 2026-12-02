"""Extra models (owned by Linh): GATv2, Const-GAT, entropy-penalty GAT.

Example registration (uncomment / extend):

    from torch_geometric.nn import GATv2Conv
    from src.models import GAT, register_model

    @register_model("gatv2")
    def _build_gatv2(in_dim, out_dim, cfg):
        return GAT(in_dim, out_dim, cfg.get("hidden", 8), cfg.get("heads", 8),
                   cfg.get("out_heads", 1), cfg.get("dropout", 0.6), conv_cls=GATv2Conv)
"""
