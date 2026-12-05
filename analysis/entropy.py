
import torch


def node_entropy(edge_index, alpha, num_nodes):
    """
    Calculate Shannon entropy and normalized entropy
    for each node and attention head.
    """

    # Ensure shape: [number of edges, number of heads]
    if alpha.ndim == 1:
        alpha = alpha.unsqueeze(1)

    # Receiving node of each edge
    destination = edge_index[1]

    # Calculate the incoming degree of each node
    degree = torch.bincount(
        destination,
        minlength=num_nodes
    )

    # Calculate the total attention of each node
    total = alpha.new_zeros(
        (num_nodes, alpha.size(1))
    )

    total = total.index_add(
        0, destination, alpha
    )

    # Normalize attention probabilities
    p = alpha / total[destination].clamp_min(1e-12)

    # Shannon entropy: -p * log2(p)
    terms = -p * p.clamp_min(1e-12).log2()

    entropy = alpha.new_zeros(
        (num_nodes, alpha.size(1))
    )

    entropy = entropy.index_add(
        0, destination, terms
    )

    # Only nodes with more than one incoming edge
    # have meaningful normalized entropy
    valid = degree > 1

    # Maximum entropy for each node
    max_entropy = (
        degree.clamp_min(2)
        .to(alpha.dtype)
        .log2()
        .unsqueeze(1)
    )

    # Normalized entropy
    normalized = entropy / max_entropy

    return entropy, normalized, degree, valid


def penalty(attentions, num_nodes):
    """
    Calculate the mean normalized attention entropy
    for entropy-regularized training.
    """

    values = []

    for edge_index, alpha in attentions:

        _, normalized, _, valid = node_entropy(
            edge_index,
            alpha,
            num_nodes
        )

        if valid.any():
            values.append(
                normalized[valid].reshape(-1)
            )

    if not values:
        return attentions[0][1].sum() * 0

    return torch.cat(values).mean()
