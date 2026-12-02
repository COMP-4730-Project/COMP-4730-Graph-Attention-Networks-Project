"""Small synthetic graphs so tests run offline in seconds."""
import torch
from torch_geometric.data import Data


def make_graph(n=60, f=8, c=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % c
    x = torch.randn(n, f, generator=g) * 0.3
    x[torch.arange(n), y] += 2.0  # class-informative features
    src, dst = [], []
    for i in range(n):
        for j in (i + c, i + 2 * c):
            if j < n:
                src += [i, j]
                dst += [j, i]
    d = Data(x=x, edge_index=torch.tensor([src, dst]), y=y)
    d.train_mask = torch.zeros(n, dtype=torch.bool); d.train_mask[:30] = True
    d.val_mask = torch.zeros(n, dtype=torch.bool); d.val_mask[30:45] = True
    d.test_mask = torch.zeros(n, dtype=torch.bool); d.test_mask[45:] = True
    return d


def make_ppi_like(n_graphs=3, n=30, f=6, c=5, seed=0):
    out = []
    for k in range(n_graphs):
        d = make_graph(n, f, 3, seed + k)
        d.y = (torch.rand(n, c, generator=torch.Generator().manual_seed(seed + k)) > 0.5).float()
        out.append(d)
    return out
