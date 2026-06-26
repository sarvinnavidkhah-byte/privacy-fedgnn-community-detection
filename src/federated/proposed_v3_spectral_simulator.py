# src/federated/proposed_v3_spectral_simulator.py

from typing import Dict, List

import numpy as np
import torch
import networkx as nx

from src.baselines.ppdsc import ppdsc_clustering
from src.baselines.spectral import spectral_clustering
from src.data.partition import create_client_partitions, build_client_graph_data
from src.evaluation.clustering import kmeans_cluster
from src.federated.attention_aggregation import attention_weights_from_losses
from src.federated.fedavg import (
    aggregate_updates,
    apply_update_to_state,
    clone_state_dict,
)
from src.federated.proposed_v3_spectral_client import (
    train_proposed_v3_spectral_client,
)
from src.models.proposed_model import ProposedFedGNN
from src.utils.sparse import normalize_adjacency_dense


def compute_graph_teacher(
    adjacency: np.ndarray,
    num_clusters: int,
    teacher_mode: str = "ppdsc",
    epsilon: float = 10.0,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, Dict]:
    """
    Build a graph-only teacher.

    teacher_mode:
    - ppdsc: privacy-preserving spectral teacher
    - spectral: ordinary spectral teacher

    No ground-truth labels are used.
    """
    if teacher_mode == "ppdsc":
        labels, embedding, info = ppdsc_clustering(
            adjacency=adjacency,
            num_clusters=num_clusters,
            epsilon=epsilon,
            seed=seed,
            diagonal_bias_correction=True,
        )

        info["teacher_mode"] = "ppdsc"
        return labels.astype(int), embedding.astype(np.float32), info

    if teacher_mode == "spectral":
        labels, embedding = spectral_clustering(
            adjacency=adjacency,
            num_clusters=num_clusters,
            seed=seed,
            normalize=True,
        )

        info = {
            "teacher_mode": "spectral",
            "epsilon": np.nan,
        }

        return labels.astype(int), embedding.astype(np.float32), info

    raise ValueError("teacher_mode must be either 'ppdsc' or 'spectral'.")


def attach_teacher_to_clients(
    clients: List[Dict],
    teacher_embedding: np.ndarray,
    pseudo_labels: np.ndarray,
) -> List[Dict]:
    out = []

    for client in clients:
        node_indices = client["node_indices"]

        item = dict(client)
        item["teacher_embedding"] = teacher_embedding[node_indices].astype(np.float32)
        item["pseudo_labels"] = pseudo_labels[node_indices].astype(int)

        out.append(item)

    return out


def embed_full_graph_v3(
    model: ProposedFedGNN,
    adjacency: np.ndarray,
    features: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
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

        Z = model.embedding(
            X,
            A_norm,
        )

    return Z.detach().cpu().numpy()


def weighted_center(
    centers: List[torch.Tensor],
    weights: List[float],
) -> torch.Tensor:
    total_weight = float(sum(weights))

    if total_weight <= 0:
        weights = [1.0 for _ in centers]
        total_weight = float(sum(weights))

    result = torch.zeros_like(centers[0])

    for center, weight in zip(centers, weights):
        result += center * (float(weight) / total_weight)

    return result


def labels_to_modularity(
    graph: nx.Graph,
    labels: np.ndarray,
) -> float:
    communities = [
        set(np.where(labels == cid)[0].tolist())
        for cid in np.unique(labels)
    ]

    try:
        return float(nx.algorithms.community.quality.modularity(graph, communities))
    except Exception:
        return -1.0


def kmeans_cluster_select_by_modularity(
    embeddings: np.ndarray,
    num_clusters: int,
    graph: nx.Graph,
    seed: int = 42,
    restarts: int = 50,
) -> np.ndarray:
    best_labels = None
    best_modularity = -1e9

    for i in range(restarts):
        labels = kmeans_cluster(
            embeddings=embeddings,
            num_clusters=num_clusters,
            seed=seed + i,
        )

        q = labels_to_modularity(
            graph=graph,
            labels=labels,
        )

        if q > best_modularity:
            best_modularity = q
            best_labels = labels

    if best_labels is None:
        return kmeans_cluster(
            embeddings=embeddings,
            num_clusters=num_clusters,
            seed=seed,
        )

    return best_labels


def train_proposed_v3_spectral_federated_model(
    dataset,
    num_clients: int = 5,
    partition_mode: str = "iid",
    rounds: int = 150,
    local_epochs: int = 5,
    learning_rate: float = 0.005,
    weight_decay: float = 1e-4,
    hidden_dim: int = 64,
    embedding_dim: int = 16,
    dropout: float = 0.1,
    use_vae: bool = True,
    use_alignment: bool = True,
    use_attention: bool = True,
    use_ldp: bool = False,
    clipping_norm: float = 1.0,
    noise_multiplier: float = 0.0,
    adaptive_ldp: bool = False,
    beta_kl: float = 0.0001,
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
    teacher_mode: str = "ppdsc",
    teacher_epsilon: float = 10.0,
    teacher_seed: int = 123,
    kmeans_restarts: int = 50,
    select_by_modularity: bool = True,
    seed: int = 42,
    device: str = "cpu",
) -> Dict:
    """
    V3: Spectral-guided federated GNN.

    Uses a graph-only teacher generated from ppDSC/Spectral.
    Does not use ground-truth labels for training.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    pseudo_labels, teacher_embedding, teacher_info = compute_graph_teacher(
        adjacency=dataset.adjacency,
        num_clusters=dataset.num_communities,
        teacher_mode=teacher_mode,
        epsilon=teacher_epsilon,
        seed=teacher_seed,
    )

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

    clients = attach_teacher_to_clients(
        clients=clients,
        teacher_embedding=teacher_embedding,
        pseudo_labels=pseudo_labels,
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

            update, components, center = train_proposed_v3_spectral_client(
                client_data=client_data,
                global_model=global_model,
                global_center=global_center,
                local_epochs=local_epochs,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                use_alignment=use_alignment,
                use_ldp=use_ldp,
                clipping_norm=clipping_norm,
                noise_multiplier=noise_multiplier,
                adaptive_ldp=adaptive_ldp,
                beta_kl=beta_kl,
                alignment_weight=alignment_weight,
                lambda_structure=lambda_structure,
                lambda_contrastive=lambda_contrastive,
                lambda_modularity=lambda_modularity,
                lambda_spectral=lambda_spectral,
                lambda_pseudo=lambda_pseudo,
                contrastive_temperature=contrastive_temperature,
                modularity_temperature=modularity_temperature,
                pseudo_temperature=pseudo_temperature,
                contrastive_feature_dropout=contrastive_feature_dropout,
                seed=seed + round_idx * 1000 + client_data["client_id"],
                device=device,
            )

            updates.append(update)
            client_sizes.append(float(client_data["num_nodes"]))
            client_losses.append(float(components["total_loss"]))
            client_centers.append(center)
            client_components.append(components)

        if not updates:
            raise RuntimeError("No valid client updates were produced.")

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

        def avg_component(name: str) -> float:
            if not client_components:
                return 0.0
            return float(np.mean([x.get(name, 0.0) for x in client_components]))

        avg_total_loss = float(np.mean(client_losses)) if client_losses else 0.0

        history.append({
            "round": round_idx + 1,
            "avg_total_loss": avg_total_loss,
            "avg_reconstruction_loss": avg_component("reconstruction_loss"),
            "avg_kl_loss": avg_component("kl_loss"),
            "avg_alignment_loss": avg_component("alignment_loss"),
            "avg_contrastive_loss": avg_component("contrastive_loss"),
            "avg_modularity_loss": avg_component("modularity_loss"),
            "avg_spectral_loss": avg_component("spectral_loss"),
            "avg_pseudo_label_loss": avg_component("pseudo_label_loss"),
            "aggregation_weights": aggregation_weights,
        })

        if (round_idx + 1) % max(1, rounds // 5) == 0:
            print(
                f"Round {round_idx + 1:03d}/{rounds} | "
                f"Loss={avg_total_loss:.4f} | "
                f"Rec={avg_component('reconstruction_loss'):.4f} | "
                f"KL={avg_component('kl_loss'):.4f} | "
                f"Align={avg_component('alignment_loss'):.4f} | "
                f"Con={avg_component('contrastive_loss'):.4f} | "
                f"Mod={avg_component('modularity_loss'):.4f} | "
                f"Spec={avg_component('spectral_loss'):.4f} | "
                f"Pseudo={avg_component('pseudo_label_loss'):.4f}"
            )

    embeddings = embed_full_graph_v3(
        model=global_model,
        adjacency=dataset.adjacency,
        features=dataset.features,
        device=device,
    )

    if select_by_modularity:
        pred_labels = kmeans_cluster_select_by_modularity(
            embeddings=embeddings,
            num_clusters=dataset.num_communities,
            graph=dataset.graph,
            seed=seed,
            restarts=kmeans_restarts,
        )
    else:
        pred_labels = kmeans_cluster(
            embeddings=embeddings,
            num_clusters=dataset.num_communities,
            seed=seed,
        )

    selected_modularity = labels_to_modularity(
        graph=dataset.graph,
        labels=pred_labels,
    )

    return {
        "model": global_model,
        "embeddings": embeddings,
        "pred_labels": pred_labels,
        "history": history,
        "partitions": partitions,
        "teacher_pseudo_labels": pseudo_labels,
        "teacher_embedding": teacher_embedding,
        "teacher_info": teacher_info,
        "selected_modularity": selected_modularity,
    }