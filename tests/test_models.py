import pytest
import torch

from src.models import GAT, GATPPI, GCN, build_model, count_params
from tests.helpers import make_graph


def test_gcn_shape():
    d = make_graph()
    out, att = GCN(8, 3)(d.x, d.edge_index)
    assert out.shape == (60, 3) and att == []


def test_gat_shape_and_attention_sums_to_one():
    d = make_graph()
    m = GAT(8, 3, hidden=4, heads=2).eval()
    out, att = m(d.x, d.edge_index, return_attention=True)
    assert out.shape == (60, 3) and len(att) == 2
    ei, alpha = att[0]
    # attention over each node's incoming edges sums to 1 (per head); self loops are added
    sums = torch.zeros(60, alpha.shape[1]).index_add_(0, ei[1], alpha)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_gat_paper_param_count_cora():
    # conv1: 1433*64 + 2*64 att + 64 bias; conv2: 64*7 + 2*7 att + 7 bias
    assert count_params(GAT(1433, 7, 8, 8, 1, 0.6)) == 92373


def test_gatppi_shape_and_attention():
    d = make_graph(f=6)
    m = GATPPI(6, 5, hidden=4, heads=2, out_heads=2).eval()
    out, att = m(d.x, d.edge_index, return_attention=True)
    assert out.shape == (60, 5) and len(att) == 3


def test_build_model_and_unknown():
    cfg = dict(hidden=4, heads=2, out_heads=1, dropout=0.1)
    assert isinstance(build_model("gat", 8, 3, cfg), GAT)
    assert isinstance(build_model("gat", 8, 3, dict(cfg, task="inductive")), GATPPI)
    with pytest.raises(ValueError):
        build_model("nope", 8, 3, cfg)


def test_eval_mode_deterministic():
    d = make_graph()
    m = GAT(8, 3, hidden=4, heads=2).eval()
    a, _ = m(d.x, d.edge_index); b, _ = m(d.x, d.edge_index)
    assert torch.equal(a, b)
