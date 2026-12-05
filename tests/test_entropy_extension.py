
import torch

from analysis.entropy import node_entropy, penalty


def test_uniform_attention():
    edge_index = torch.tensor([
        [0, 1, 2, 3],
        [0, 0, 0, 0]
    ])

    alpha = torch.tensor([
        [0.25],
        [0.25],
        [0.25],
        [0.25]
    ])

    entropy, normalized, degree, valid = node_entropy(
        edge_index, alpha, 4
    )

    assert torch.isclose(
        entropy[0, 0],
        torch.tensor(2.0)
    )

    assert torch.isclose(
        normalized[0, 0],
        torch.tensor(1.0)
    )

    assert degree[0] == 4
    assert valid[0]


def test_concentrated_attention():
    edge_index = torch.tensor([
        [0, 1, 2, 3],
        [0, 0, 0, 0]
    ])

    alpha = torch.tensor([
        [1.0],
        [0.0],
        [0.0],
        [0.0]
    ])

    entropy, normalized, _, _ = node_entropy(
        edge_index, alpha, 4
    )

    assert torch.isclose(
        entropy[0, 0],
        torch.tensor(0.0)
    )

    assert torch.isclose(
        normalized[0, 0],
        torch.tensor(0.0)
    )


def test_single_neighbor():
    edge_index = torch.tensor([
        [0],
        [0]
    ])

    alpha = torch.tensor([[1.0]])

    entropy, _, degree, valid = node_entropy(
        edge_index, alpha, 1
    )

    assert degree[0] == 1
    assert not valid[0]
    assert entropy[0, 0] == 0


def test_multiple_heads():
    edge_index = torch.tensor([
        [0, 1],
        [0, 0]
    ])

    alpha = torch.tensor([
        [0.5, 1.0],
        [0.5, 0.0]
    ])

    _, normalized, _, _ = node_entropy(
        edge_index, alpha, 2
    )

    expected = torch.tensor([1.0, 0.0])

    assert torch.allclose(
        normalized[0],
        expected,
        atol=1e-6
    )


def test_normalized_entropy_range():
    edge_index = torch.tensor([
        [0, 1, 2],
        [0, 0, 0]
    ])

    alpha = torch.tensor([
        [0.7],
        [0.2],
        [0.1]
    ])

    _, normalized, _, valid = node_entropy(
        edge_index, alpha, 3
    )

    assert (normalized[valid] >= -1e-6).all()
    assert (normalized[valid] <= 1.0 + 1e-6).all()


def test_entropy_gradient():
    edge_index = torch.tensor([
        [0, 1],
        [0, 0]
    ])

    alpha = torch.tensor(
        [[0.2], [0.8]],
        requires_grad=True
    )

    _, normalized, _, valid = node_entropy(
        edge_index, alpha, 2
    )

    loss = normalized[valid].mean()

    loss.backward()

    assert alpha.grad is not None
    assert torch.isfinite(alpha.grad).all()


def test_entropy_penalty():
    edge_index = torch.tensor([
        [0, 1],
        [0, 0]
    ])

    alpha = torch.tensor([
        [0.5],
        [0.5]
    ])

    attentions = [(edge_index, alpha)]

    result = penalty(attentions, 2)

    assert torch.isclose(
        result,
        torch.tensor(1.0)
    )
