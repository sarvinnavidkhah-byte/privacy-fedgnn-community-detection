from typing import Dict
import torch

from src.models.graph_autoencoder import GraphAutoEncoder
from src.training.losses import adjacency_reconstruction_loss
from src.utils.sparse import normalize_adjacency_dense
from src.federated.fedavg import clone_state_dict, compute_state_update
from src.privacy.ldp import apply_ldp_to_update


def train_local_graph_autoencoder_client(
    client_data: Dict,
    global_model: GraphAutoEncoder,
    local_epochs: int = 5,
    learning_rate: float = 0.01,
    weight_decay: float = 1e-4,
    use_ldp: bool = False,
    clipping_norm: float = 1.0,
    noise_multiplier: float = 0.0,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[Dict[str, torch.Tensor], float]:
    """
    Train one local client and return its model update.
    """
    torch.manual_seed(seed)

    local_model = GraphAutoEncoder(
        input_dim=global_model.encoder.gcn1.linear.in_features,
        hidden_dim=global_model.encoder.gcn1.linear.out_features,
        embedding_dim=global_model.encoder.gcn2.linear.out_features,
        dropout=global_model.encoder.dropout,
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

    norm_adj = normalize_adjacency_dense(adjacency, add_self_loops=True)

    optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    local_model.train()
    final_loss = 0.0

    for _ in range(local_epochs):
        optimizer.zero_grad()

        logits, _ = local_model(features, norm_adj)
        loss = adjacency_reconstruction_loss(logits, adjacency)

        loss.backward()
        optimizer.step()

        final_loss = float(loss.detach().cpu())

    local_state = clone_state_dict(local_model.state_dict())

    update = compute_state_update(
        local_state=local_state,
        global_state=global_state,
    )

    if use_ldp:
        update = apply_ldp_to_update(
            update_state=update,
            clipping_norm=clipping_norm,
            noise_multiplier=noise_multiplier,
            seed=seed,
        )

    return update, final_loss


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
