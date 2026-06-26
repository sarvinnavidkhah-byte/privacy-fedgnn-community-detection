import torch
import torch.nn.functional as F


def adjacency_reconstruction_loss(
    logits: torch.Tensor,
    adjacency: torch.Tensor,
) -> torch.Tensor:
    """
    Binary cross entropy reconstruction loss on off-diagonal entries.

    The diagonal is ignored.
    """
    n = adjacency.shape[0]

    mask = ~torch.eye(n, dtype=torch.bool, device=adjacency.device)

    target = adjacency.float()[mask]
    pred_logits = logits[mask]

    positive_count = torch.sum(target)
    negative_count = target.numel() - positive_count

    if positive_count.item() < 1:
        pos_weight = torch.tensor(1.0, device=adjacency.device)
    else:
        pos_weight = negative_count / (positive_count + 1e-12)

    loss = F.binary_cross_entropy_with_logits(
        pred_logits,
        target,
        pos_weight=pos_weight,
    )

    return loss


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
