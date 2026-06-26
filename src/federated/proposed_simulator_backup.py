from typing import Dict, List

import numpy as np
import torch

from src.data.partition import create_client_partitions, build_client_graph_data
from src.evaluation.clustering import kmeans_cluster
from src.federated.attention_aggregation import attention_weights_from_losses
from src.federated.fedavg import (
    aggregate_updates,
    apply_update_to_state,
    clone_state_dict,
)
from src.federated.proposed_client import train_proposed_client
from src.models.proposed_model import ProposedFedGNN
from src.utils.sparse import normalize_adjacency_dense


def embed_full_graph_proposed(
    model: ProposedFedGNN,
    adjacency: np.ndarray,
    features: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """
    Generate full-graph embeddings using global proposed model.
    """
    model.eval()

    with torch.no_grad():
        A = torch.tensor(
            adjacency,
            dtype=torch.float32,
            device=device,
        )

        X = torch.tensor(
            features,
            dtype=torch.float32,
            device=device,
        )

        A_norm = normalize_adjacency_dense(
            A,
            add_self_loops=True,
        )

        Z = model.embedding(X, A_norm)

    return Z.detach().cpu().numpy()


def weighted_center(
    centers: List[torch.Tensor],
    weights: List[float],
) -> torch.Tensor:
    """
    Weighted average of client embedding centers.
    """
    total_weight = float(sum(weights))

    if total_weight <= 0:
        weights = [1.0 for _ in centers]
        total_weight = float(sum(weights))

    result = torch.zeros_like(centers[0])

    for center, weight in zip(centers, weights):
        result += center * (float(weight) / total_weight)

    return result


def train_proposed_federated_model(
    dataset,
    num_clients: int = 4,
    partition_mode: str = "iid",
    rounds: int = 50,
    local_epochs: int = 5,
    learning_rate: float = 0.01,
    hidden_dim: int = 32,
    embedding_dim: int = 16,
    dropout: float = 0.2,
    use_vae: bool = True,
    use_alignment: bool = True,
    use_attention: bool = True,
    use_ldp: bool = True,
    clipping_norm: float = 1.0,
    noise_multiplier: float = 0.05,
    beta_kl: float = 0.01,
    alignment_weight: float = 0.1,
    seed: int = 42,
    device: str = "cpu",
) -> Dict:
    """
    Train the proposed privacy-preserving federated community detection model.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    partitions = create_client_partitions(
        num_nodes=dataset.num_nodes,
        num_clients=num_clients,
        labels=dataset.labels,
        mode=partition_mode,
        seed=seed,
    )

    clients = build_client_graph_data(
        adjacency=dataset.adjacency,
        features=dataset.features,
        labels=dataset.labels,
        partitions=partitions,
    )

    global_model = ProposedFedGNN(
        input_dim=dataset.feature_dim,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        dropout=dropout,
        use_vae=use_vae,
    ).to(device)

    global_center = None
    history = []

    for round_idx in range(rounds):
        global_state = clone_state_dict(global_model.state_dict())

        updates = []
        client_sizes = []
        client_losses = []
        client_centers = []
        client_components = []

        for client_data in clients:
            if client_data["num_nodes"] < 2:
                continue

            update, components, center = train_proposed_client(
                client_data=client_data,
                global_model=global_model,
                global_center=global_center,
                local_epochs=local_epochs,
                learning_rate=learning_rate,
                use_alignment=use_alignment,
                use_ldp=use_ldp,
                clipping_norm=clipping_norm,
                noise_multiplier=noise_multiplier,
                beta_kl=beta_kl,
                alignment_weight=alignment_weight,
                seed=seed + round_idx * 1000 + client_data["client_id"],
                device=device,
            )

            updates.append(update)
            client_sizes.append(float(client_data["num_nodes"]))
            client_losses.append(float(components["total_loss"]))
            client_centers.append(center)
            client_components.append(components)

        if use_attention:
            aggregation_weights = attention_weights_from_losses(
                losses=client_losses,
                client_sizes=client_sizes,
                temperature=1.0,
            )
        else:
            aggregation_weights = client_sizes

        aggregated_update = aggregate_updates(
            updates=updates,
            weights=aggregation_weights,
        )

        new_state = apply_update_to_state(
            global_state=global_state,
            update=aggregated_update,
        )

        global_model.load_state_dict(new_state)

        if use_alignment and len(client_centers) > 0:
            global_center = weighted_center(
                centers=client_centers,
                weights=client_sizes,
            )

        avg_total_loss = float(np.mean(client_losses)) if client_losses else 0.0
        avg_rec_loss = float(np.mean([x["reconstruction_loss"] for x in client_components])) if client_components else 0.0
        avg_kl_loss = float(np.mean([x["kl_loss"] for x in client_components])) if client_components else 0.0
        avg_align_loss = float(np.mean([x["alignment_loss"] for x in client_components])) if client_components else 0.0

        history.append({
            "round": round_idx + 1,
            "avg_total_loss": avg_total_loss,
            "avg_reconstruction_loss": avg_rec_loss,
            "avg_kl_loss": avg_kl_loss,
            "avg_alignment_loss": avg_align_loss,
            "aggregation_weights": aggregation_weights,
        })

        if (round_idx + 1) % max(1, rounds // 5) == 0:
            print(
                f"Round {round_idx + 1:03d}/{rounds} | "
                f"Loss: {avg_total_loss:.4f} | "
                f"Rec: {avg_rec_loss:.4f} | "
                f"KL: {avg_kl_loss:.4f} | "
                f"Align: {avg_align_loss:.4f}"
            )

    embeddings = embed_full_graph_proposed(
        model=global_model,
        adjacency=dataset.adjacency,
        features=dataset.features,
        device=device,
    )

    pred_labels = kmeans_cluster(
        embeddings=embeddings,
        num_clusters=dataset.num_communities,
        seed=seed,
    )

    return {
        "model": global_model,
        "embeddings": embeddings,
        "pred_labels": pred_labels,
        "history": history,
        "partitions": partitions,
    }


# Run command:
# python scripts\run_proposed_karate.py
