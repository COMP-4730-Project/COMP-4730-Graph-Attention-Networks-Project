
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
    for layer, (edge_index, alpha) in enumerate(attentions, 1):

        if alpha.ndim == 1:
            alpha = alpha.unsqueeze(1)

        if not torch.isfinite(alpha).all() or (alpha < 0).any():
            raise ValueError(f"Layer {layer}: non-finite or negative attention.")

        # Accumulate in float64 to avoid rounding on high-degree nodes.
        alpha = alpha.double()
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
            atol=1e-4, rtol=0
        ):
            raise ValueError(
                f"Layer {layer}: invalid attention distribution; "
                f"max sum error={(sums[valid] - 1).abs().max().item():.8g}"
            )

    return logits, attentions
