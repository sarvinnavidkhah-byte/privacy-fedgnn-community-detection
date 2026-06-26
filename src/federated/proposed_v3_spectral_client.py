# src/federated/proposed_v3_spectral_client.py

from typing import Dict

import torch
import torch.nn.functional as F

from src.federated.fedavg import clone_state_dict, compute_state_update
from src.models.proposed_model import ProposedFedGNN
from src.privacy.ldp import apply_ldp_to_update
from src.training.proposed_v3_losses import proposed_v3_total_loss
from src.utils.sparse import normalize_adjacency_dense


def train_proposed_v3_spectral_client(
    client_data: Dict,
    global_model: ProposedFedGNN,
    global_center: torch.Tensor | None = None,
    local_epochs: int = 5,
    learning_rate: float = 0.005,
    weight_decay: float = 1e-4,
    use_alignment: bool = True,
    use_ldp: bool = False,
    clipping_norm: float = 1.0,
    noise_multiplier: float = 0.0,
    adaptive_ldp: bool = False,
    beta_kl: float = 0.001,
    alignment_weight: float = 0.05,
    lambda_structure: float = 1.0,
    lambda_contrastive: float = 0.1,
    lambda_modularity: float = 0.05,
    lambda_spectral: float = 1.0,
    lambda_pseudo: float = 1.0,
    contrastive_temperature: float = 0.5,
    modularity_temperature: float = 0.5,
    pseudo_temperature: float = 0.5,
    contrastive_feature_dropout: float = 0.1,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[Dict[str, torch.Tensor], dict, torch.Tensor]:
    torch.manual_seed(seed)

    local_model = ProposedFedGNN(
        input_dim=global_model.input_dim,
        hidden_dim=global_model.hidden_dim,
        embedding_dim=global_model.embedding_dim,
        dropout=global_model.dropout,
        use_vae=global_model.use_vae,
    ).to(device)

    global_state = clone_state_dict(global_model.state_dict())
    local_model.load_state_dict(global_state)

    adjacency = torch.tensor(
        client_data["adjacency"],
        dtype=torch.float32,
        device=device,
    )

    features = torch.tensor(
        client_data["features"],
        dtype=torch.float32,
        device=device,
    )

    teacher_embedding = torch.tensor(
        client_data["teacher_embedding"],
        dtype=torch.float32,
        device=device,
    )

    pseudo_labels = torch.tensor(
        client_data["pseudo_labels"],
        dtype=torch.long,
        device=device,
    )

    norm_adj = normalize_adjacency_dense(
        adjacency,
        add_self_loops=True,
    )

    optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    final_components = None
    final_mu = None

    for _ in range(local_epochs):
        local_model.train()
        optimizer.zero_grad()

        logits, z, mu, logstd = local_model(
            features,
            norm_adj,
        )

        z_view1 = None
        z_view2 = None

        if lambda_contrastive > 0:
            x_view1 = F.dropout(
                features,
                p=contrastive_feature_dropout,
                training=True,
            )

            x_view2 = F.dropout(
                features,
                p=contrastive_feature_dropout,
                training=True,
            )

            _, z_view1, _, _ = local_model(
                x_view1,
                norm_adj,
            )

            _, z_view2, _, _ = local_model(
                x_view2,
                norm_adj,
            )

        loss, components = proposed_v3_total_loss(
            logits=logits,
            adjacency=adjacency,
            mu=mu,
            logstd=logstd,
            global_center=global_center if use_alignment else None,
            use_vae=global_model.use_vae,
            beta_kl=beta_kl,
            alignment_weight=alignment_weight,
            z_view1=z_view1,
            z_view2=z_view2,
            teacher_embedding=teacher_embedding,
            pseudo_labels=pseudo_labels,
            lambda_structure=lambda_structure,
            lambda_contrastive=lambda_contrastive,
            lambda_modularity=lambda_modularity,
            lambda_spectral=lambda_spectral,
            lambda_pseudo=lambda_pseudo,
            contrastive_temperature=contrastive_temperature,
            modularity_temperature=modularity_temperature,
            pseudo_temperature=pseudo_temperature,
        )

        loss.backward()
        optimizer.step()

        final_components = components
        final_mu = mu.detach()

    local_state = clone_state_dict(local_model.state_dict())

    update = compute_state_update(
        local_state=local_state,
        global_state=global_state,
    )

    if use_ldp:
        effective_noise = noise_multiplier

        if adaptive_ldp:
            degree = adjacency.sum(dim=1)
            avg_degree = float(degree.mean().detach().cpu())
            effective_noise = noise_multiplier / (1.0 + avg_degree)

        update = apply_ldp_to_update(
            update_state=update,
            clipping_norm=clipping_norm,
            noise_multiplier=effective_noise,
            seed=seed,
        )

    if final_mu is None:
        final_mu = torch.zeros(
            (client_data["num_nodes"], global_model.embedding_dim),
            device=device,
        )

    local_center = torch.mean(final_mu, dim=0).detach().cpu()

    return update, final_components, local_center