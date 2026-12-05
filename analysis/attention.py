
import torch


@torch.no_grad()
def get_attention(model, data):
    model.eval()

    # Extract predictions and attention weights
    logits, attentions = model(
        data.x,
        data.edge_index,
        return_attention=True
    )

    if not attentions:
        raise ValueError("The model returned no attention weights.")

    # Validate attention weights for each layer
    for edge_index, alpha in attentions:

        if alpha.ndim == 1:
            alpha = alpha.unsqueeze(1)

        destination = edge_index[1]

        # Sum attention weights for each node and head
        sums = alpha.new_zeros(
            (data.num_nodes, alpha.size(1))
        )

        sums = sums.index_add(
            0, destination, alpha
        )

        degree = torch.bincount(
            destination,
            minlength=data.num_nodes
        )

        valid = degree > 0

        # Check that attention weights sum to 1
        if not torch.allclose(
            sums[valid],
            torch.ones_like(sums[valid]),
            atol=1e-5
        ):
            raise ValueError(
                "Invalid attention probability distribution."
            )

    return logits, attentions
