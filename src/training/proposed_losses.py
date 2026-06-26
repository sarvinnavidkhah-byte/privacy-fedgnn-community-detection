import torch
import torch.nn.functional as F


def reconstruction_loss_with_logits(
    logits: torch.Tensor,
    adjacency: torch.Tensor,
) -> torch.Tensor:
    """
    Weighted binary cross entropy on off-diagonal entries.
    This preserves local graph structure.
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


def contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.5,
) -> torch.Tensor:
    """
    Symmetric node-level contrastive loss.
    Prevents embedding collapse and improves community separability.
    """
    if z1.shape[0] < 2:
        return torch.tensor(0.0, device=z1.device)

    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    logits_12 = torch.mm(z1, z2.T) / temperature
    logits_21 = torch.mm(z2, z1.T) / temperature

    labels = torch.arange(z1.shape[0], device=z1.device)

    loss_12 = F.cross_entropy(logits_12, labels)
    loss_21 = F.cross_entropy(logits_21, labels)

    return 0.5 * (loss_12 + loss_21)


def modularity_loss_from_embeddings(
    adjacency: torch.Tensor,
    z: torch.Tensor,
    temperature: float = 0.5,
) -> torch.Tensor:
    """
    Differentiable modularity-inspired loss.

    It does not use ground-truth labels.
    It encourages nodes with stronger-than-random connectivity
    to have similar embeddings.
    """
    n = adjacency.shape[0]

    if n < 2:
        return torch.tensor(0.0, device=adjacency.device)

    A = adjacency.float()
    A = A.clone()

    # remove self-loops for modularity calculation
    eye = torch.eye(n, dtype=torch.bool, device=A.device)
    A[eye] = 0.0

    degree = A.sum(dim=1)
    two_m = degree.sum()

    if two_m.item() <= 1e-12:
        return torch.tensor(0.0, device=adjacency.device)

    expected = torch.outer(degree, degree) / (two_m + 1e-12)
    modularity_matrix = A - expected

    z_norm = F.normalize(z, dim=1)
    similarity = torch.sigmoid(torch.mm(z_norm, z_norm.T) / temperature)
    similarity = similarity.masked_fill(eye, 0.0)

    q_soft = torch.sum(modularity_matrix * similarity) / (two_m + 1e-12)

    return -q_soft


def proposed_total_loss(
    logits: torch.Tensor,
    adjacency: torch.Tensor,
    mu: torch.Tensor,
    logstd: torch.Tensor,
    global_center: torch.Tensor | None = None,
    use_vae: bool = True,
    beta_kl: float = 0.01,
    alignment_weight: float = 0.1,
    z_view1: torch.Tensor | None = None,
    z_view2: torch.Tensor | None = None,
    lambda_structure: float = 1.0,
    lambda_contrastive: float = 0.0,
    lambda_modularity: float = 0.0,
    contrastive_temperature: float = 0.5,
    modularity_temperature: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """
    V2 total loss:

        L_total =
            lambda_structure * L_reconstruction
          + beta_kl * L_KL
          + alignment_weight * L_alignment
          + lambda_contrastive * L_contrastive
          + lambda_modularity * L_modularity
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

    if z_view1 is not None and z_view2 is not None and lambda_contrastive > 0:
        con_loss = contrastive_loss(
            z1=z_view1,
            z2=z_view2,
            temperature=contrastive_temperature,
        )
    else:
        con_loss = torch.tensor(0.0, device=adjacency.device)

    if lambda_modularity > 0:
        mod_loss = modularity_loss_from_embeddings(
            adjacency=adjacency,
            z=mu,
            temperature=modularity_temperature,
        )
    else:
        mod_loss = torch.tensor(0.0, device=adjacency.device)

    total = (
        lambda_structure * rec_loss
        + beta_kl * kl_loss
        + alignment_weight * align_loss
        + lambda_contrastive * con_loss
        + lambda_modularity * mod_loss
    )

    components = {
        "total_loss": float(total.detach().cpu()),
        "reconstruction_loss": float(rec_loss.detach().cpu()),
        "kl_loss": float(kl_loss.detach().cpu()),
        "alignment_loss": float(align_loss.detach().cpu()),
        "contrastive_loss": float(con_loss.detach().cpu()),
        "modularity_loss": float(mod_loss.detach().cpu()),
    }

    return total, components