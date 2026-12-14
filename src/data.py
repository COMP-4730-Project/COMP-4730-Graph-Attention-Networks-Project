"""Dataset loading (Cora, Citeseer, Pubmed, PPI) and dataset statistics."""
import torch_geometric.transforms as T
from torch_geometric.datasets import PPI, Planetoid
from src.data_extra import EXTRA
from src.data_extra import get_dataset as get_extra
    
# Table 1 of the GAT paper (Velickovic et al., 2018)
PAPER_STATS = {
    "cora": dict(nodes=2708, edges=5429, features=1433, classes=7, train=140, val=500, test=1000),
    "citeseer": dict(nodes=3327, edges=4732, features=3703, classes=6, train=120, val=500, test=1000),
    "pubmed": dict(nodes=19717, edges=44338, features=500, classes=3, train=60, val=500, test=1000),
    "ppi": dict(nodes=56944, edges=818716, features=50, classes=121, train=20, val=2, test=2),
}
PLANETOID = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}


def get_dataset(name, root="data", seed=0):
    name = name.lower()
    if name in PLANETOID:
        ds = Planetoid(root, PLANETOID[name], transform=T.NormalizeFeatures())
        return dict(name=name, kind="transductive", data=ds[0],
                    num_features=ds.num_features, num_classes=ds.num_classes)
    if name == "ppi":
        tr, va, te = (PPI(f"{root}/PPI", split=s) for s in ("train", "val", "test"))
        return dict(name=name, kind="inductive", train=tr, val=va, test=te,
                    num_features=tr.num_features, num_classes=tr.num_classes)
    if name in EXTRA:
        return get_extra(name, root, seed)

    raise ValueError(f"Unknown dataset '{name}'.")


def dataset_statistics(ds):
    if ds["kind"] == "transductive":
        d = ds["data"]
        return dict(dataset=ds["name"], nodes=d.num_nodes, edges=d.num_edges // 2,
                    features=ds["num_features"], classes=ds["num_classes"],
                    train=int(d.train_mask.sum()), val=int(d.val_mask.sum()),
                    test=int(d.test_mask.sum()))
    n = sum(g.num_nodes for s in ("train", "val", "test") for g in ds[s])
    e = sum(g.num_edges for s in ("train", "val", "test") for g in ds[s]) // 2
    return dict(dataset="ppi", nodes=n, edges=e, features=ds["num_features"],
                classes=ds["num_classes"], train=len(ds["train"]), val=len(ds["val"]),
                test=len(ds["test"]))
