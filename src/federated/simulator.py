from typing import Dict, List
import numpy as np
import torch

from src.data.partition import create_client_partitions, build_client_graph_data
from src.models.graph_autoencoder import GraphAutoEncoder
from src.federated.client import train_local_graph_autoencoder_client
from src.federated.fedavg import (
    clone_state_dict,
    aggregate_updates,
    apply_update_to_state,
)
from src.utils.sparse import normalize_adjacency_dense
from src.evaluation.clustering import kmeans_cluster


def embed_full_graph(
    model: GraphAutoEncoder,
    adjacency: np.ndarray,
    features: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """
    Generate embeddings for the full graph using the global model.
    """
    model.eval()

    with torch.no_grad():
        A = torch.tensor(adjacency, dtype=torch.float32, device=device)
        X = torch.tensor(features, dtype=torch.float32, device=device)
        A_norm = normalize_adjacency_dense(A, add_self_loops=True)

        Z = model.encode(X, A_norm)

    return Z.detach().cpu().numpy()


def train_federated_graph_autoencoder(
    dataset,
    num_clients: int = 4,
    partition_mode: str = "iid",
    rounds: int = 50,
    local_epochs: int = 5,
    learning_rate: float = 0.01,
    hidden_dim: int = 32,
    embedding_dim: int = 16,
    dropout: float = 0.2,
    use_ldp: bool = False,
    clipping_norm: float = 1.0,
    noise_multiplier: float = 0.0,
    seed: int = 42,
    device: str = "cpu",
) -> Dict:
    """
    Federated GCN autoencoder training.

    It trains unsupervised using adjacency reconstruction, then applies KMeans
    on the final global embeddings for community detection.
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

    global_model = GraphAutoEncoder(
        input_dim=dataset.feature_dim,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        dropout=dropout,
    ).to(device)

    history: List[Dict] = []

    for round_idx in range(rounds):
        global_state = clone_state_dict(global_model.state_dict())

        updates = []
        weights = []
        client_losses = []

        for client_data in clients:
            if client_data["num_nodes"] < 2:
                continue

            update, loss = train_local_graph_autoencoder_client(
                client_data=client_data,
                global_model=global_model,
                local_epochs=local_epochs,
                learning_rate=learning_rate,
                use_ldp=use_ldp,
                clipping_norm=clipping_norm,
                noise_multiplier=noise_multiplier,
                seed=seed + round_idx * 1000 + client_data["client_id"],
                device=device,
            )

            updates.append(update)
            weights.append(float(client_data["num_nodes"]))
            client_losses.append(loss)

        aggregated_update = aggregate_updates(updates, weights)
        new_state = apply_update_to_state(global_state, aggregated_update)
        global_model.load_state_dict(new_state)

        avg_loss = float(np.mean(client_losses)) if client_losses else 0.0

        history.append({
            "round": round_idx + 1,
            "avg_client_loss": avg_loss,
        })

        if (round_idx + 1) % max(1, rounds // 5) == 0:
            print(
                f"Round {round_idx + 1:03d}/{rounds} | "
                f"Avg client loss: {avg_loss:.4f}"
            )

    embeddings = embed_full_graph(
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
# python scripts\run_fedgnn_ldp_karate.py
