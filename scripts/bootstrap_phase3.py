# scripts/bootstrap_phase3.py

from pathlib import Path
import textwrap

PROJECT_FILES = {
    "src/privacy/ldp.py": r'''
from typing import Dict
import torch


def state_update_global_norm(update_state: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Compute global L2 norm of a model update dictionary.
    """
    squared_norm = torch.tensor(0.0)

    for value in update_state.values():
        squared_norm += torch.sum(value.float() ** 2).cpu()

    return torch.sqrt(squared_norm + 1e-12)


def clip_model_update(
    update_state: Dict[str, torch.Tensor],
    clipping_norm: float,
) -> Dict[str, torch.Tensor]:
    """
    Clip a model update using global L2 norm.
    """
    if clipping_norm <= 0:
        raise ValueError("clipping_norm must be positive.")

    global_norm = state_update_global_norm(update_state)
    scale = min(1.0, clipping_norm / float(global_norm + 1e-12))

    clipped = {
        key: value * scale
        for key, value in update_state.items()
    }

    return clipped


def add_gaussian_noise_to_update(
    update_state: Dict[str, torch.Tensor],
    clipping_norm: float,
    noise_multiplier: float,
    seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Add Gaussian noise to a clipped model update.

    noise_std = noise_multiplier * clipping_norm
    """
    if noise_multiplier < 0:
        raise ValueError("noise_multiplier must be non-negative.")

    if noise_multiplier == 0:
        return {
            key: value.clone()
            for key, value in update_state.items()
        }

    generator = torch.Generator(device="cpu")

    if seed is not None:
        generator.manual_seed(seed)

    noise_std = noise_multiplier * clipping_norm

    noisy_update = {}

    for key, value in update_state.items():
        value_cpu = value.detach().cpu()
        noise = torch.randn(
            value_cpu.shape,
            generator=generator,
            dtype=value_cpu.dtype,
        ) * noise_std

        noisy_update[key] = value_cpu + noise

    return noisy_update


def apply_ldp_to_update(
    update_state: Dict[str, torch.Tensor],
    clipping_norm: float,
    noise_multiplier: float,
    seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Apply local differential privacy style protection:
    1. Clip update
    2. Add Gaussian noise
    """
    clipped_update = clip_model_update(
        update_state=update_state,
        clipping_norm=clipping_norm,
    )

    noisy_update = add_gaussian_noise_to_update(
        update_state=clipped_update,
        clipping_norm=clipping_norm,
        noise_multiplier=noise_multiplier,
        seed=seed,
    )

    return noisy_update


# Run command:
# python -m pytest tests\test_ldp.py -v
''',

    "src/data/partition.py": r'''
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
''',

    "src/utils/sparse.py": r'''
import torch


def normalize_adjacency_dense(
    adjacency: torch.Tensor,
    add_self_loops: bool = True,
) -> torch.Tensor:
    """
    Symmetric normalized adjacency:
        D^-1/2 A D^-1/2
    """
    A = adjacency.float()

    if add_self_loops:
        A = A + torch.eye(A.shape[0], device=A.device, dtype=A.dtype)

    degree = torch.sum(A, dim=1)
    degree_inv_sqrt = torch.pow(degree + 1e-12, -0.5)
    D_inv_sqrt = torch.diag(degree_inv_sqrt)

    return D_inv_sqrt @ A @ D_inv_sqrt


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
''',

    "src/models/gcn.py": r'''
import torch
from torch import nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """
    Simple dense GCN layer:
        H = A_norm X W
    """

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        return norm_adj @ self.linear(x)


class GCNEncoder(nn.Module):
    """
    Two-layer GCN encoder.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        embedding_dim: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gcn1 = GCNLayer(input_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, embedding_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        h = self.gcn1(x, norm_adj)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        z = self.gcn2(h, norm_adj)
        return z


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
''',

    "src/models/graph_autoencoder.py": r'''
import torch
from torch import nn

from src.models.gcn import GCNEncoder


class GraphAutoEncoder(nn.Module):
    """
    GCN-based graph autoencoder.

    Encoder:
        GCN

    Decoder:
        sigmoid(Z Z^T)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        embedding_dim: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = GCNEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

    def encode(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, norm_adj)

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return z @ z.T

    def forward(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, norm_adj)
        logits = self.decode_logits(z)
        return logits, z


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
''',

    "src/training/losses.py": r'''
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
''',

    "src/federated/fedavg.py": r'''
from typing import Dict, List
import torch


def clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in state_dict.items()
    }


def compute_state_update(
    local_state: Dict[str, torch.Tensor],
    global_state: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    return {
        key: local_state[key].detach().cpu() - global_state[key].detach().cpu()
        for key in global_state.keys()
    }


def aggregate_updates(
    updates: List[Dict[str, torch.Tensor]],
    weights: List[float],
) -> Dict[str, torch.Tensor]:
    """
    Weighted average of client model updates.
    """
    if len(updates) == 0:
        raise ValueError("updates cannot be empty.")

    if len(updates) != len(weights):
        raise ValueError("updates and weights must have same length.")

    total_weight = float(sum(weights))

    if total_weight <= 0:
        raise ValueError("total weight must be positive.")

    aggregated = {}

    for key in updates[0].keys():
        aggregated[key] = torch.zeros_like(updates[0][key].detach().cpu())

    for update, weight in zip(updates, weights):
        scale = float(weight) / total_weight

        for key in aggregated.keys():
            aggregated[key] += update[key].detach().cpu() * scale

    return aggregated


def apply_update_to_state(
    global_state: Dict[str, torch.Tensor],
    update: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    return {
        key: global_state[key].detach().cpu() + update[key].detach().cpu()
        for key in global_state.keys()
    }


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
''',

    "src/federated/client.py": r'''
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
''',

    "src/federated/simulator.py": r'''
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
''',

    "scripts/run_fedgnn_ldp_karate.py": r'''
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_karate import load_karate
from src.evaluation.metrics import clustering_metrics
from src.federated.simulator import train_federated_graph_autoencoder
from src.utils.io import ensure_dir
from src.visualization.plots import save_metric_line_plot


def parse_values(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    grouped = df.groupby(
        ["dataset", "method", "noise_multiplier", "clipping_norm", "num_clients"],
        as_index=False,
    )

    records = []

    for keys, group in grouped:
        dataset, method, noise_multiplier, clipping_norm, num_clients = keys

        row = {
            "dataset": dataset,
            "method": method,
            "noise_multiplier": noise_multiplier,
            "clipping_norm": clipping_norm,
            "num_clients": num_clients,
            "repeats": len(group),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))

        records.append(row)

    return pd.DataFrame(records).sort_values("noise_multiplier")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-multipliers", type=str, default="0.0,0.05,0.1,0.2,0.3")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--num-clients", type=int, default=4)
    parser.add_argument("--partition-mode", type=str, default="iid", choices=["iid", "non_iid"])
    parser.add_argument("--clipping-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = load_karate(add_identity_features=True)
    noise_values = parse_values(args.noise_multipliers)

    print("\nRunning FedGNN + LDP baseline on Karate Club")
    print(f"Nodes: {dataset.num_nodes}")
    print(f"Edges: {dataset.num_edges}")
    print(f"Clients: {args.num_clients}")
    print(f"Partition mode: {args.partition_mode}")
    print(f"Noise multipliers: {noise_values}")

    rows = []

    for noise in noise_values:
        for repeat in range(args.repeats):
            seed = args.seed + repeat

            use_ldp = noise > 0.0
            method = "FedGNN" if not use_ldp else "FedGNN + LDP"

            result = train_federated_graph_autoencoder(
                dataset=dataset,
                num_clients=args.num_clients,
                partition_mode=args.partition_mode,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
                learning_rate=0.01,
                hidden_dim=32,
                embedding_dim=16,
                dropout=0.2,
                use_ldp=use_ldp,
                clipping_norm=args.clipping_norm,
                noise_multiplier=noise,
                seed=seed,
                device="cpu",
            )

            metrics = clustering_metrics(
                y_true=dataset.labels,
                y_pred=result["pred_labels"],
                graph=dataset.graph,
            )

            final_loss = result["history"][-1]["avg_client_loss"]

            row = {
                "dataset": "karate",
                "method": method,
                "noise_multiplier": noise,
                "clipping_norm": args.clipping_norm,
                "repeat": repeat,
                "seed": seed,
                "num_clients": args.num_clients,
                "partition_mode": args.partition_mode,
                "final_loss": final_loss,
            }
            row.update(metrics)
            rows.append(row)

            print(
                f"noise={noise:<5} repeat={repeat + 1:<3} "
                f"NMI={metrics['nmi']:.4f} ARI={metrics['ari']:.4f} "
                f"F1={metrics['macro_f1']:.4f}"
            )

    raw_df = pd.DataFrame(rows)
    summary_df = build_summary(raw_df)

    csv_dir = ensure_dir(ROOT / "outputs" / "results" / "csv")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    raw_path = csv_dir / "karate_fedgnn_ldp_raw_results.csv"
    summary_path = csv_dir / "karate_fedgnn_ldp_results.csv"

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    for metric in ["nmi", "ari", "macro_f1", "accuracy", "modularity"]:
        png_path = fig_dir / f"karate_fedgnn_ldp_noise_{metric}.png"

        save_metric_line_plot(
            df=summary_df,
            x_col="noise_multiplier",
            y_col=f"{metric}_mean",
            group_col="method",
            output_path=png_path,
            title=f"Karate FedGNN + LDP Noise Curve: {metric}",
        )

    print("\nKarate FedGNN + LDP summary:")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(f"Raw CSV: {raw_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"Figures: {fig_dir}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
''',

    "scripts/run_fedgnn_ldp_dblp.py": r'''
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_dblp import load_dblp_subset
from src.evaluation.metrics import clustering_metrics
from src.federated.simulator import train_federated_graph_autoencoder
from src.utils.io import ensure_dir
from src.visualization.plots import save_metric_line_plot


def parse_values(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    grouped = df.groupby(
        ["dataset", "method", "noise_multiplier", "clipping_norm", "num_clients"],
        as_index=False,
    )

    records = []

    for keys, group in grouped:
        dataset, method, noise_multiplier, clipping_norm, num_clients = keys

        row = {
            "dataset": dataset,
            "method": method,
            "noise_multiplier": noise_multiplier,
            "clipping_norm": clipping_norm,
            "num_clients": num_clients,
            "repeats": len(group),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))

        records.append(row)

    return pd.DataFrame(records).sort_values("noise_multiplier")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-multipliers", type=str, default="0.0,0.05,0.1,0.2")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--num-clients", type=int, default=5)
    parser.add_argument("--partition-mode", type=str, default="iid", choices=["iid", "non_iid"])
    parser.add_argument("--clipping-norm", type=float, default=1.0)
    parser.add_argument("--num-communities", type=int, default=5)
    parser.add_argument("--max-nodes-per-community", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=args.num_communities,
        max_nodes_per_community=args.max_nodes_per_community,
        seed=args.seed,
    )

    noise_values = parse_values(args.noise_multipliers)

    print("\nRunning FedGNN + LDP baseline on DBLP subset")
    print(f"Nodes: {dataset.num_nodes}")
    print(f"Edges: {dataset.num_edges}")
    print(f"Communities: {dataset.num_communities}")
    print(f"Clients: {args.num_clients}")
    print(f"Partition mode: {args.partition_mode}")
    print(f"Noise multipliers: {noise_values}")

    rows = []

    for noise in noise_values:
        for repeat in range(args.repeats):
            seed = args.seed + repeat

            use_ldp = noise > 0.0
            method = "FedGNN" if not use_ldp else "FedGNN + LDP"

            result = train_federated_graph_autoencoder(
                dataset=dataset,
                num_clients=args.num_clients,
                partition_mode=args.partition_mode,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
                learning_rate=0.01,
                hidden_dim=32,
                embedding_dim=16,
                dropout=0.2,
                use_ldp=use_ldp,
                clipping_norm=args.clipping_norm,
                noise_multiplier=noise,
                seed=seed,
                device="cpu",
            )

            metrics = clustering_metrics(
                y_true=dataset.labels,
                y_pred=result["pred_labels"],
                graph=dataset.graph,
            )

            final_loss = result["history"][-1]["avg_client_loss"]

            row = {
                "dataset": "dblp_subset",
                "method": method,
                "noise_multiplier": noise,
                "clipping_norm": args.clipping_norm,
                "repeat": repeat,
                "seed": seed,
                "num_clients": args.num_clients,
                "partition_mode": args.partition_mode,
                "final_loss": final_loss,
                "num_nodes": dataset.num_nodes,
                "num_edges": dataset.num_edges,
                "num_communities": dataset.num_communities,
            }
            row.update(metrics)
            rows.append(row)

            print(
                f"noise={noise:<5} repeat={repeat + 1:<3} "
                f"NMI={metrics['nmi']:.4f} ARI={metrics['ari']:.4f} "
                f"F1={metrics['macro_f1']:.4f}"
            )

    raw_df = pd.DataFrame(rows)
    summary_df = build_summary(raw_df)

    csv_dir = ensure_dir(ROOT / "outputs" / "results" / "csv")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    raw_path = csv_dir / "dblp_fedgnn_ldp_raw_results.csv"
    summary_path = csv_dir / "dblp_fedgnn_ldp_results.csv"

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    for metric in ["nmi", "ari", "macro_f1", "accuracy", "modularity"]:
        png_path = fig_dir / f"dblp_fedgnn_ldp_noise_{metric}.png"

        save_metric_line_plot(
            df=summary_df,
            x_col="noise_multiplier",
            y_col=f"{metric}_mean",
            group_col="method",
            output_path=png_path,
            title=f"DBLP FedGNN + LDP Noise Curve: {metric}",
        )

    print("\nDBLP FedGNN + LDP summary:")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(f"Raw CSV: {raw_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"Figures: {fig_dir}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_fedgnn_ldp_dblp.py
''',

    "scripts/run_phase3_fedgnn_ldp.py": r'''
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_command(command: list[str]) -> None:
    print("\n" + "=" * 80)
    print("Running:", " ".join(command))
    print("=" * 80)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    run_command([
        sys.executable,
        "scripts/run_fedgnn_ldp_karate.py",
    ])

    run_command([
        sys.executable,
        "scripts/run_fedgnn_ldp_dblp.py",
        "--repeats",
        "1",
        "--rounds",
        "20",
        "--local-epochs",
        "2",
        "--max-nodes-per-community",
        "100",
    ])

    run_command([
        sys.executable,
        "-m",
        "pytest",
        "tests/test_partition.py",
        "tests/test_ldp.py",
    ])

    print("\nPhase 3 completed successfully.")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_phase3_fedgnn_ldp.py
''',

    "scripts/run_fedgnn_ldp.py": r'''
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("\nRunning:", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["karate", "dblp", "all"],
        default="all",
    )
    args = parser.parse_args()

    if args.dataset in ["karate", "all"]:
        run([sys.executable, "scripts/run_fedgnn_ldp_karate.py"])

    if args.dataset in ["dblp", "all"]:
        run([sys.executable, "scripts/run_fedgnn_ldp_dblp.py"])


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_fedgnn_ldp.py --dataset all
''',

    "tests/test_partition.py": r'''
import numpy as np

from src.data.partition import create_client_partitions


def test_iid_partition_assigns_all_nodes_once():
    num_nodes = 20
    partitions = create_client_partitions(
        num_nodes=num_nodes,
        num_clients=4,
        mode="iid",
        seed=42,
    )

    merged = np.concatenate(partitions)

    assert len(merged) == num_nodes
    assert len(np.unique(merged)) == num_nodes
    assert set(merged.tolist()) == set(range(num_nodes))


def test_non_iid_partition_assigns_all_nodes_once():
    num_nodes = 20
    labels = np.array([0] * 10 + [1] * 10)

    partitions = create_client_partitions(
        num_nodes=num_nodes,
        num_clients=4,
        labels=labels,
        mode="non_iid",
        seed=42,
    )

    merged = np.concatenate(partitions)

    assert len(merged) == num_nodes
    assert len(np.unique(merged)) == num_nodes
    assert set(merged.tolist()) == set(range(num_nodes))


# Run command:
# python -m pytest tests\test_partition.py -v
''',

    "tests/test_ldp.py": r'''
import torch

from src.privacy.ldp import (
    state_update_global_norm,
    clip_model_update,
    add_gaussian_noise_to_update,
    apply_ldp_to_update,
)


def test_state_update_global_norm():
    update = {
        "w": torch.tensor([3.0, 4.0]),
    }

    norm = state_update_global_norm(update)

    assert abs(float(norm) - 5.0) < 1e-5


def test_clip_model_update():
    update = {
        "w": torch.tensor([3.0, 4.0]),
    }

    clipped = clip_model_update(
        update_state=update,
        clipping_norm=1.0,
    )

    norm = state_update_global_norm(clipped)

    assert float(norm) <= 1.0001


def test_add_gaussian_noise_no_noise():
    update = {
        "w": torch.tensor([1.0, 2.0]),
    }

    noisy = add_gaussian_noise_to_update(
        update_state=update,
        clipping_norm=1.0,
        noise_multiplier=0.0,
        seed=42,
    )

    assert torch.allclose(noisy["w"], update["w"])


def test_apply_ldp_to_update_shape():
    update = {
        "w": torch.tensor([1.0, 2.0, 3.0]),
        "b": torch.tensor([1.0]),
    }

    protected = apply_ldp_to_update(
        update_state=update,
        clipping_norm=1.0,
        noise_multiplier=0.1,
        seed=42,
    )

    assert protected["w"].shape == update["w"].shape
    assert protected["b"].shape == update["b"].shape


# Run command:
# python -m pytest tests\test_ldp.py -v
''',
}


def write_file(path: str, content: str) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = textwrap.dedent(content).strip() + "\n"
    file_path.write_text(cleaned, encoding="utf-8")


def main():
    for path, content in PROJECT_FILES.items():
        write_file(path, content)
        print(f"Written: {path}")

    print("\nPhase 3 files created successfully.")
    print("\nNext commands:")
    print("python scripts\\run_fedgnn_ldp_karate.py")
    print("python scripts\\run_fedgnn_ldp_dblp.py")
    print("python scripts\\run_phase3_fedgnn_ldp.py")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\bootstrap_phase3.py