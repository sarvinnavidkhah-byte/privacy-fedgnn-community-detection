import torch
import torch.nn.functional as F


def reconstruction_loss_with_logits(
    logits: torch.Tensor,
    adjacency: torch.Tensor,
) -> torch.Tensor:
    """
    Weighted binary cross entropy on off-diagonal entries.
    """
    n = adjacency.shape[0]

    mask = ~torch.eye(
        n,
        dtype=torch.bool,
        device=adjacency.device,
    )

    target = adjacency.float()[mask]
    pred_logits = logits[mask]

    positive_count = torch.sum(target)
    negative_count = target.numel() - positive_count

    if positive_count.item() < 1:
        pos_weight = torch.tensor(1.0, device=adjacency.device)
    else:
        pos_weight = negative_count / (positive_count + 1e-12)

    return F.binary_cross_entropy_with_logits(
        pred_logits,
        target,
        pos_weight=pos_weight,
    )


def kl_divergence_loss(
    mu: torch.Tensor,
    logstd: torch.Tensor,
) -> torch.Tensor:
    """
    KL divergence for VGAE latent variable.
    """
    kl = -0.5 * torch.mean(
        torch.sum(
            1.0 + 2.0 * logstd - mu.pow(2) - torch.exp(2.0 * logstd),
            dim=1,
        )
    )

    return kl


def structural_alignment_loss(
    local_mu: torch.Tensor,
    global_center: torch.Tensor | None,
) -> torch.Tensor:
    """
    Align local embedding distribution with the global embedding center.
    """
    if global_center is None:
        return torch.tensor(0.0, device=local_mu.device)

    local_center = torch.mean(local_mu, dim=0)
    global_center = global_center.to(local_mu.device)

    return torch.mean((local_center - global_center) ** 2)


def proposed_total_loss(
    logits: torch.Tensor,
    adjacency: torch.Tensor,
    mu: torch.Tensor,
    logstd: torch.Tensor,
    global_center: torch.Tensor | None = None,
    use_vae: bool = True,
    beta_kl: float = 0.01,
    alignment_weight: float = 0.1,
) -> tuple[torch.Tensor, dict]:
    """
    Proposed loss:
        reconstruction + beta_kl * KL + alignment_weight * alignment
    """
    rec_loss = reconstruction_loss_with_logits(
        logits=logits,
        adjacency=adjacency,
    )

    if use_vae:
        kl_loss = kl_divergence_loss(mu, logstd)
    else:
        kl_loss = torch.tensor(0.0, device=adjacency.device)

    align_loss = structural_alignment_loss(
        local_mu=mu,
        global_center=global_center,
    )

    total = rec_loss + beta_kl * kl_loss + alignment_weight * align_loss

    components = {
        "total_loss": float(total.detach().cpu()),
        "reconstruction_loss": float(rec_loss.detach().cpu()),
        "kl_loss": float(kl_loss.detach().cpu()),
        "alignment_loss": float(align_loss.detach().cpu()),
    }

    return total, components


# Run command:
# python -m pytest tests\test_proposed_model.py -v
