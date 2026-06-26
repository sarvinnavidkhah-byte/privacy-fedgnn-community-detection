# src/training/proposed_v3_losses.py

import torch
import torch.nn.functional as F


def reconstruction_loss_with_logits(
    logits: torch.Tensor,
    adjacency: torch.Tensor,
) -> torch.Tensor:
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
    return -0.5 * torch.mean(
        torch.sum(
            1.0 + 2.0 * logstd - mu.pow(2) - torch.exp(2.0 * logstd),
            dim=1,
        )
    )


def structural_alignment_loss(
    local_mu: torch.Tensor,
    global_center: torch.Tensor | None,
) -> torch.Tensor:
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
    n = adjacency.shape[0]

    if n < 2:
        return torch.tensor(0.0, device=adjacency.device)

    A = adjacency.float().clone()

    eye = torch.eye(
        n,
        dtype=torch.bool,
        device=A.device,
    )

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


def spectral_projection_distillation_loss(
    student_z: torch.Tensor,
    teacher_u: torch.Tensor | None,
) -> torch.Tensor:
    """
    Graph-only spectral distillation.
    It uses teacher eigen-space / ppDSC embedding, not ground-truth labels.

    Loss = || P_student - P_teacher ||^2
    """
    if teacher_u is None:
        return torch.tensor(0.0, device=student_z.device)

    if student_z.shape[0] < 2:
        return torch.tensor(0.0, device=student_z.device)

    teacher_u = teacher_u.to(student_z.device).float()

    z = F.normalize(student_z, dim=1)
    u = F.normalize(teacher_u, dim=1)

    p_student = torch.mm(z, z.T)
    p_teacher = torch.mm(u, u.T)

    return torch.mean((p_student - p_teacher) ** 2)


def pseudo_label_pairwise_loss(
    z: torch.Tensor,
    pseudo_labels: torch.Tensor | None,
    temperature: float = 0.5,
) -> torch.Tensor:
    """
    Pseudo-label pairwise clustering loss.
    Pseudo labels are produced by a graph-only teacher such as ppDSC/Spectral,
    not by true labels.

    Same pseudo-cluster nodes should have high similarity.
    Different pseudo-cluster nodes should have low similarity.
    """
    if pseudo_labels is None:
        return torch.tensor(0.0, device=z.device)

    if z.shape[0] < 2:
        return torch.tensor(0.0, device=z.device)

    pseudo_labels = pseudo_labels.to(z.device).long()

    n = z.shape[0]

    eye = torch.eye(
        n,
        dtype=torch.bool,
        device=z.device,
    )

    z_norm = F.normalize(z, dim=1)
    logits = torch.mm(z_norm, z_norm.T) / temperature

    target = (
        pseudo_labels[:, None] == pseudo_labels[None, :]
    ).float()

    logits = logits[~eye]
    target = target[~eye]

    positive_count = torch.sum(target)
    negative_count = target.numel() - positive_count

    if positive_count.item() < 1:
        pos_weight = torch.tensor(1.0, device=z.device)
    else:
        pos_weight = negative_count / (positive_count + 1e-12)

    return F.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=pos_weight,
    )


def proposed_v3_total_loss(
    logits: torch.Tensor,
    adjacency: torch.Tensor,
    mu: torch.Tensor,
    logstd: torch.Tensor,
    global_center: torch.Tensor | None = None,
    use_vae: bool = True,
    beta_kl: float = 0.001,
    alignment_weight: float = 0.05,
    z_view1: torch.Tensor | None = None,
    z_view2: torch.Tensor | None = None,
    teacher_embedding: torch.Tensor | None = None,
    pseudo_labels: torch.Tensor | None = None,
    lambda_structure: float = 1.0,
    lambda_contrastive: float = 0.1,
    lambda_modularity: float = 0.05,
    lambda_spectral: float = 1.0,
    lambda_pseudo: float = 1.0,
    contrastive_temperature: float = 0.5,
    modularity_temperature: float = 0.5,
    pseudo_temperature: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    rec_loss = reconstruction_loss_with_logits(
        logits=logits,
        adjacency=adjacency,
    )

    if use_vae:
        kl_loss = kl_divergence_loss(
            mu=mu,
            logstd=logstd,
        )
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

    if lambda_spectral > 0:
        spec_loss = spectral_projection_distillation_loss(
            student_z=mu,
            teacher_u=teacher_embedding,
        )
    else:
        spec_loss = torch.tensor(0.0, device=adjacency.device)

    if lambda_pseudo > 0:
        pseudo_loss = pseudo_label_pairwise_loss(
            z=mu,
            pseudo_labels=pseudo_labels,
            temperature=pseudo_temperature,
        )
    else:
        pseudo_loss = torch.tensor(0.0, device=adjacency.device)

    total = (
        lambda_structure * rec_loss
        + beta_kl * kl_loss
        + alignment_weight * align_loss
        + lambda_contrastive * con_loss
        + lambda_modularity * mod_loss
        + lambda_spectral * spec_loss
        + lambda_pseudo * pseudo_loss
    )

    components = {
        "total_loss": float(total.detach().cpu()),
        "reconstruction_loss": float(rec_loss.detach().cpu()),
        "kl_loss": float(kl_loss.detach().cpu()),
        "alignment_loss": float(align_loss.detach().cpu()),
        "contrastive_loss": float(con_loss.detach().cpu()),
        "modularity_loss": float(mod_loss.detach().cpu()),
        "spectral_loss": float(spec_loss.detach().cpu()),
        "pseudo_label_loss": float(pseudo_loss.detach().cpu()),
    }

    return total, components