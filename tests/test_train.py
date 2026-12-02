import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from src.models import GAT, GCN
from src.train import EarlyStopper, evaluate_inductive, train_inductive, train_transductive
from tests.helpers import make_graph, make_ppi_like


def test_early_stopper_patience_and_best_state():
    m = nn.Linear(1, 1)
    s = EarlyStopper(patience=3)
    assert not s.step(0, 0.5, 1.0, m)
    assert s.best_epoch == 0
    stops = [s.step(e, 0.4, 1.5, m) for e in (1, 2, 3)]
    assert stops == [False, False, True]
    assert s.best_epoch == 0 and s.best_val == 0.5


def test_early_stopper_counter_resets_on_either_improvement():
    m = nn.Linear(1, 1)
    s = EarlyStopper(patience=2)
    s.step(0, 0.5, 1.0, m)
    s.step(1, 0.4, 1.5, m)      # worse -> counter 1
    s.step(2, 0.4, 0.9, m)      # loss improved -> reset
    assert s.counter == 0


def test_transductive_training_learns():
    d = make_graph()
    cfg = dict(lr=0.02, weight_decay=5e-4, patience=30, max_epochs=150)
    val, test, ep = train_transductive(GCN(8, 3, 16, 2, 0.1), d, cfg, "cpu")
    assert test > 0.8 and val > 0.8


def test_gat_training_learns():
    d = make_graph()
    cfg = dict(lr=0.01, weight_decay=5e-4, patience=30, max_epochs=150)
    _, test, _ = train_transductive(GAT(8, 3, 4, 2, 1, 0.1), d, cfg, "cpu")
    assert test > 0.8


class _Scripted(nn.Module):
    def __init__(self, flip=False):
        super().__init__(); self.flip = flip

    def forward(self, x, edge_index, return_attention=False):
        return (-x if self.flip else x), []


def _loader(flip=False):
    gs = make_ppi_like(2, 10, 5, 5)
    for g in gs:
        g.x = (g.y * 2 - 1) * 3.0  # logits whose sign equals the label
    return DataLoader(gs, batch_size=2)


def test_evaluate_inductive_f1_perfect_and_flipped():
    f1, _ = evaluate_inductive(_Scripted(), _loader(), "cpu")
    assert f1 == 1.0
    f1, _ = evaluate_inductive(_Scripted(flip=True), _loader(), "cpu")
    assert f1 == 0.0


def test_train_inductive_runs():
    ds = dict(train=make_ppi_like(3, 20, 6, 5), val=make_ppi_like(1, 20, 6, 5, 9),
              test=make_ppi_like(1, 20, 6, 5, 8))
    from src.models import GATPPI
    cfg = dict(lr=0.005, weight_decay=0.0, patience=5, max_epochs=3, batch_size=2)
    val, test, ep = train_inductive(GATPPI(6, 5, 4, 2, 2, 0.0), ds, cfg, "cpu")
    assert 0 <= val <= 1 and 0 <= test <= 1
