from typing import Dict, List, Optional
import numpy as np


def create_client_partitions(
    num_nodes: int,
    num_clients: int,
    labels: Optional[np.ndarray] = None,
    mode: str = "iid",
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Partition nodes into federated clients.

    Modes:
    - iid: random node split
    - non_iid: label-sorted split, creating heterogeneous clients
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive.")

    if num_clients > num_nodes:
        raise ValueError("num_clients cannot be larger than num_nodes.")

    rng = np.random.default_rng(seed)
    indices = np.arange(num_nodes)

    if mode == "iid":
        rng.shuffle(indices)

    elif mode == "non_iid":
        if labels is None:
            raise ValueError("labels are required for non_iid partitioning.")

        labels = np.asarray(labels)
        indices = indices[np.argsort(labels)]

    else:
        raise ValueError("mode must be either 'iid' or 'non_iid'.")

    partitions = np.array_split(indices, num_clients)

    return [part.astype(int) for part in partitions]


def build_client_graph_data(
    adjacency: np.ndarray,
    features: np.ndarray,
    labels: Optional[np.ndarray],
    partitions: List[np.ndarray],
) -> List[Dict]:
    """
    Build local induced subgraph data for each client.
    """
    clients = []

    for client_id, node_indices in enumerate(partitions):
        local_adjacency = adjacency[np.ix_(node_indices, node_indices)]
        local_features = features[node_indices]

        if labels is not None:
            local_labels = labels[node_indices]
        else:
            local_labels = None

        clients.append({
            "client_id": client_id,
            "node_indices": node_indices,
            "adjacency": local_adjacency.astype(np.float32),
            "features": local_features.astype(np.float32),
            "labels": local_labels,
            "num_nodes": len(node_indices),
        })

    return clients


# Run command:
# python -m pytest tests\test_partition.py -v
