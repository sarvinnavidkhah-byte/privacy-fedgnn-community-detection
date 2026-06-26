# scripts/bootstrap_phase4.py

from pathlib import Path
import textwrap

PROJECT_FILES = {
    "src/utils/sparse.py": r'''
import numpy as np
import torch


def normalize_adjacency_dense(adjacency, add_self_loops: bool = True):
    """
    Symmetric normalized adjacency:
        D^-1/2 A D^-1/2

    Supports both NumPy arrays and PyTorch tensors.
    """
    if isinstance(adjacency, torch.Tensor):
        A = adjacency.float()

        if add_self_loops:
            A = A + torch.eye(A.shape[0], device=A.device, dtype=A.dtype)

        degree = torch.sum(A, dim=1)
        degree_inv_sqrt = torch.pow(degree + 1e-12, -0.5)
        D_inv_sqrt = torch.diag(degree_inv_sqrt)

        return D_inv_sqrt @ A @ D_inv_sqrt

    A = np.asarray(adjacency, dtype=np.float32)

    if add_self_loops:
        A = A + np.eye(A.shape[0], dtype=np.float32)

    degree = A.sum(axis=1)
    degree_inv_sqrt = np.power(degree + 1e-12, -0.5)

    return degree_inv_sqrt[:, None] * A * degree_inv_sqrt[None, :]


# Run command:
# python -m pytest tests\test_proposed_model.py -v
''',

    "src/models/vgae.py": r'''
import torch
from torch import nn
import torch.nn.functional as F

from src.models.gcn import GCNLayer


class VGAEEncoder(nn.Module):
    """
    Variational GCN encoder.

    Produces:
        mu
        logstd
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        embedding_dim: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.gcn_hidden = GCNLayer(input_dim, hidden_dim)
        self.gcn_mu = GCNLayer(hidden_dim, embedding_dim)
        self.gcn_logstd = GCNLayer(hidden_dim, embedding_dim)

        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.gcn_hidden(x, norm_adj)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        mu = self.gcn_mu(h, norm_adj)
        logstd = self.gcn_logstd(h, norm_adj)
        logstd = torch.clamp(logstd, min=-10.0, max=10.0)

        return mu, logstd


# Run command:
# python -m pytest tests\test_proposed_model.py -v
''',

    "src/models/proposed_model.py": r'''
import torch
from torch import nn

from src.models.gcn import GCNEncoder
from src.models.vgae import VGAEEncoder


class ProposedFedGNN(nn.Module):
    """
    Proposed model.

    Components:
    - GCN encoder
    - Optional VAE latent sampling
    - Inner-product adjacency reconstruction decoder
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        embedding_dim: int = 16,
        dropout: float = 0.2,
        use_vae: bool = True,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.dropout = dropout
        self.use_vae = use_vae

        if use_vae:
            self.encoder = VGAEEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim,
                dropout=dropout,
            )
        else:
            self.encoder = GCNEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim,
                dropout=dropout,
            )

    def encode(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_vae:
            mu, logstd = self.encoder(x, norm_adj)
            return mu, logstd

        z = self.encoder(x, norm_adj)
        logstd = torch.zeros_like(z)
        return z, logstd

    def reparameterize(
        self,
        mu: torch.Tensor,
        logstd: torch.Tensor,
    ) -> torch.Tensor:
        if self.training and self.use_vae:
            eps = torch.randn_like(logstd)
            return mu + eps * torch.exp(logstd)

        return mu

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return z @ z.T

    def forward(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logstd = self.encode(x, norm_adj)
        z = self.reparameterize(mu, logstd)
        logits = self.decode_logits(z)

        return logits, z, mu, logstd

    def embedding(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> torch.Tensor:
        self.eval()

        with torch.no_grad():
            mu, _ = self.encode(x, norm_adj)

        return mu


# Run command:
# python -m pytest tests\test_proposed_model.py -v
''',

    "src/training/proposed_losses.py": r'''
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
''',

    "src/federated/attention_aggregation.py": r'''
import numpy as np


def attention_weights_from_losses(
    losses: list[float],
    client_sizes: list[float] | None = None,
    temperature: float = 1.0,
) -> list[float]:
    """
    Compute attention weights from client losses.

    Lower loss receives higher weight.

    If client_sizes is provided, loss-based attention is multiplied
    by client size importance.
    """
    if len(losses) == 0:
        raise ValueError("losses cannot be empty.")

    values = -temperature * np.asarray(losses, dtype=float)
    values = values - np.max(values)

    weights = np.exp(values)
    weights = weights / (weights.sum() + 1e-12)

    if client_sizes is not None:
        sizes = np.asarray(client_sizes, dtype=float)
        sizes = sizes / (sizes.sum() + 1e-12)

        weights = weights * sizes
        weights = weights / (weights.sum() + 1e-12)

    return weights.tolist()


# Run command:
# python -m pytest tests\test_attention.py -v
''',

    "src/federated/proposed_client.py": r'''
from typing import Dict

import torch

from src.federated.fedavg import clone_state_dict, compute_state_update
from src.models.proposed_model import ProposedFedGNN
from src.privacy.ldp import apply_ldp_to_update
from src.training.proposed_losses import proposed_total_loss
from src.utils.sparse import normalize_adjacency_dense


def train_proposed_client(
    client_data: Dict,
    global_model: ProposedFedGNN,
    global_center: torch.Tensor | None = None,
    local_epochs: int = 5,
    learning_rate: float = 0.01,
    weight_decay: float = 1e-4,
    use_alignment: bool = True,
    use_ldp: bool = False,
    clipping_norm: float = 1.0,
    noise_multiplier: float = 0.0,
    beta_kl: float = 0.01,
    alignment_weight: float = 0.1,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[Dict[str, torch.Tensor], dict, torch.Tensor]:
    """
    Train proposed model on one local client.

    Returns:
        protected or unprotected model update
        loss components
        local embedding center
    """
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

        logits, z, mu, logstd = local_model(features, norm_adj)

        loss, components = proposed_total_loss(
            logits=logits,
            adjacency=adjacency,
            mu=mu,
            logstd=logstd,
            global_center=global_center if use_alignment else None,
            use_vae=global_model.use_vae,
            beta_kl=beta_kl,
            alignment_weight=alignment_weight,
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
        update = apply_ldp_to_update(
            update_state=update,
            clipping_norm=clipping_norm,
            noise_multiplier=noise_multiplier,
            seed=seed,
        )

    local_center = torch.mean(final_mu, dim=0).detach().cpu()

    return update, final_components, local_center


# Run command:
# python scripts\run_proposed_karate.py
''',

    "src/federated/proposed_simulator.py": r'''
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
''',

    "scripts/run_proposed_karate.py": r'''
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_karate import load_karate
from src.evaluation.metrics import clustering_metrics
from src.federated.proposed_simulator import train_proposed_federated_model
from src.utils.io import ensure_dir, save_json
from src.visualization.plots import save_metric_line_plot


def parse_values(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    grouped = df.groupby(
        ["dataset", "method", "noise_multiplier", "num_clients", "partition_mode"],
        as_index=False,
    )

    records = []

    for keys, group in grouped:
        dataset, method, noise_multiplier, num_clients, partition_mode = keys

        row = {
            "dataset": dataset,
            "method": method,
            "noise_multiplier": noise_multiplier,
            "num_clients": num_clients,
            "partition_mode": partition_mode,
            "repeats": len(group),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))

        row["final_loss_mean"] = float(group["final_loss"].mean())
        row["final_loss_std"] = float(group["final_loss"].std(ddof=0))

        records.append(row)

    return pd.DataFrame(records).sort_values("noise_multiplier")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-multipliers", type=str, default="0.0,0.05,0.1,0.2")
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

    print("\nRunning Proposed Model on Karate Club")
    print(f"Nodes: {dataset.num_nodes}")
    print(f"Edges: {dataset.num_edges}")
    print(f"Clients: {args.num_clients}")
    print(f"Noise multipliers: {noise_values}")

    rows = []
    last_history = None

    for noise in noise_values:
        for repeat in range(args.repeats):
            seed = args.seed + repeat

            result = train_proposed_federated_model(
                dataset=dataset,
                num_clients=args.num_clients,
                partition_mode=args.partition_mode,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
                learning_rate=0.01,
                hidden_dim=32,
                embedding_dim=16,
                dropout=0.2,
                use_vae=True,
                use_alignment=True,
                use_attention=True,
                use_ldp=noise > 0.0,
                clipping_norm=args.clipping_norm,
                noise_multiplier=noise,
                beta_kl=0.01,
                alignment_weight=0.1,
                seed=seed,
                device="cpu",
            )

            metrics = clustering_metrics(
                y_true=dataset.labels,
                y_pred=result["pred_labels"],
                graph=dataset.graph,
            )

            final_loss = result["history"][-1]["avg_total_loss"]
            last_history = result["history"]

            row = {
                "dataset": "karate",
                "method": "Proposed",
                "noise_multiplier": noise,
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
    json_dir = ensure_dir(ROOT / "outputs" / "results" / "json")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    raw_path = csv_dir / "karate_proposed_raw_results.csv"
    summary_path = csv_dir / "karate_proposed_results.csv"
    history_path = json_dir / "karate_proposed_last_history.json"

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    save_json(last_history, history_path)

    for metric in ["nmi", "ari", "macro_f1", "accuracy", "modularity"]:
        png_path = fig_dir / f"karate_proposed_noise_{metric}.png"

        save_metric_line_plot(
            df=summary_df,
            x_col="noise_multiplier",
            y_col=f"{metric}_mean",
            group_col="method",
            output_path=png_path,
            title=f"Karate Proposed Model Noise Curve: {metric}",
        )

    print("\nKarate Proposed summary:")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(f"Raw CSV: {raw_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"History JSON: {history_path}")
    print(f"Figures: {fig_dir}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_proposed_karate.py
''',

    "scripts/run_proposed_dblp.py": r'''
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_dblp import load_dblp_subset
from src.evaluation.metrics import clustering_metrics
from src.federated.proposed_simulator import train_proposed_federated_model
from src.utils.io import ensure_dir, save_json
from src.visualization.plots import save_metric_line_plot


def parse_values(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["nmi", "ari", "macro_f1", "accuracy", "modularity"]

    grouped = df.groupby(
        ["dataset", "method", "noise_multiplier", "num_clients", "partition_mode"],
        as_index=False,
    )

    records = []

    for keys, group in grouped:
        dataset, method, noise_multiplier, num_clients, partition_mode = keys

        row = {
            "dataset": dataset,
            "method": method,
            "noise_multiplier": noise_multiplier,
            "num_clients": num_clients,
            "partition_mode": partition_mode,
            "repeats": len(group),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))

        row["final_loss_mean"] = float(group["final_loss"].mean())
        row["final_loss_std"] = float(group["final_loss"].std(ddof=0))

        records.append(row)

    return pd.DataFrame(records).sort_values("noise_multiplier")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-multipliers", type=str, default="0.0,0.05,0.1")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--num-clients", type=int, default=5)
    parser.add_argument("--partition-mode", type=str, default="iid", choices=["iid", "non_iid"])
    parser.add_argument("--clipping-norm", type=float, default=1.0)
    parser.add_argument("--num-communities", type=int, default=5)
    parser.add_argument("--max-nodes-per-community", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = load_dblp_subset(
        raw_dir=ROOT / "data" / "raw" / "dblp",
        num_communities=args.num_communities,
        max_nodes_per_community=args.max_nodes_per_community,
        seed=args.seed,
    )

    noise_values = parse_values(args.noise_multipliers)

    print("\nRunning Proposed Model on DBLP subset")
    print(f"Nodes: {dataset.num_nodes}")
    print(f"Edges: {dataset.num_edges}")
    print(f"Communities: {dataset.num_communities}")
    print(f"Clients: {args.num_clients}")
    print(f"Noise multipliers: {noise_values}")

    rows = []
    last_history = None

    for noise in noise_values:
        for repeat in range(args.repeats):
            seed = args.seed + repeat

            result = train_proposed_federated_model(
                dataset=dataset,
                num_clients=args.num_clients,
                partition_mode=args.partition_mode,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
                learning_rate=0.01,
                hidden_dim=32,
                embedding_dim=16,
                dropout=0.2,
                use_vae=True,
                use_alignment=True,
                use_attention=True,
                use_ldp=noise > 0.0,
                clipping_norm=args.clipping_norm,
                noise_multiplier=noise,
                beta_kl=0.01,
                alignment_weight=0.1,
                seed=seed,
                device="cpu",
            )

            metrics = clustering_metrics(
                y_true=dataset.labels,
                y_pred=result["pred_labels"],
                graph=dataset.graph,
            )

            final_loss = result["history"][-1]["avg_total_loss"]
            last_history = result["history"]

            row = {
                "dataset": "dblp_subset",
                "method": "Proposed",
                "noise_multiplier": noise,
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
    json_dir = ensure_dir(ROOT / "outputs" / "results" / "json")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    raw_path = csv_dir / "dblp_proposed_raw_results.csv"
    summary_path = csv_dir / "dblp_proposed_results.csv"
    history_path = json_dir / "dblp_proposed_last_history.json"

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    save_json(last_history, history_path)

    for metric in ["nmi", "ari", "macro_f1", "accuracy", "modularity"]:
        png_path = fig_dir / f"dblp_proposed_noise_{metric}.png"

        save_metric_line_plot(
            df=summary_df,
            x_col="noise_multiplier",
            y_col=f"{metric}_mean",
            group_col="method",
            output_path=png_path,
            title=f"DBLP Proposed Model Noise Curve: {metric}",
        )

    print("\nDBLP Proposed summary:")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(f"Raw CSV: {raw_path}")
    print(f"Summary CSV: {summary_path}")
    print(f"History JSON: {history_path}")
    print(f"Figures: {fig_dir}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_proposed_dblp.py
''',

    "scripts/run_proposed_ablation_karate.py": r'''
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data.load_karate import load_karate
from src.evaluation.metrics import clustering_metrics
from src.federated.proposed_simulator import train_proposed_federated_model
from src.utils.io import ensure_dir
from src.visualization.plots import save_metrics_bar_plot


def main():
    dataset = load_karate(add_identity_features=True)

    experiments = [
        {
            "name": "Full Proposed",
            "use_vae": True,
            "use_alignment": True,
            "use_attention": True,
            "use_ldp": True,
            "noise_multiplier": 0.05,
        },
        {
            "name": "No VAE",
            "use_vae": False,
            "use_alignment": True,
            "use_attention": True,
            "use_ldp": True,
            "noise_multiplier": 0.05,
        },
        {
            "name": "No Alignment",
            "use_vae": True,
            "use_alignment": False,
            "use_attention": True,
            "use_ldp": True,
            "noise_multiplier": 0.05,
        },
        {
            "name": "No Attention",
            "use_vae": True,
            "use_alignment": True,
            "use_attention": False,
            "use_ldp": True,
            "noise_multiplier": 0.05,
        },
        {
            "name": "No LDP",
            "use_vae": True,
            "use_alignment": True,
            "use_attention": True,
            "use_ldp": False,
            "noise_multiplier": 0.0,
        },
    ]

    rows = []

    print("\nRunning Proposed Model Ablation on Karate Club")

    for exp in experiments:
        print(f"\nExperiment: {exp['name']}")

        result = train_proposed_federated_model(
            dataset=dataset,
            num_clients=4,
            partition_mode="iid",
            rounds=40,
            local_epochs=5,
            learning_rate=0.01,
            hidden_dim=32,
            embedding_dim=16,
            dropout=0.2,
            use_vae=exp["use_vae"],
            use_alignment=exp["use_alignment"],
            use_attention=exp["use_attention"],
            use_ldp=exp["use_ldp"],
            clipping_norm=1.0,
            noise_multiplier=exp["noise_multiplier"],
            beta_kl=0.01,
            alignment_weight=0.1,
            seed=42,
            device="cpu",
        )

        metrics = clustering_metrics(
            y_true=dataset.labels,
            y_pred=result["pred_labels"],
            graph=dataset.graph,
        )

        row = {
            "dataset": "karate",
            "method": exp["name"],
            "final_loss": result["history"][-1]["avg_total_loss"],
        }
        row.update(metrics)

        rows.append(row)

        print(
            f"NMI={metrics['nmi']:.4f} | "
            f"ARI={metrics['ari']:.4f} | "
            f"F1={metrics['macro_f1']:.4f}"
        )

    df = pd.DataFrame(rows)

    csv_dir = ensure_dir(ROOT / "outputs" / "results" / "csv")
    fig_dir = ensure_dir(ROOT / "outputs" / "figures")

    csv_path = csv_dir / "karate_proposed_ablation_results.csv"
    png_path = fig_dir / "karate_proposed_ablation_metrics.png"
    pdf_path = fig_dir / "karate_proposed_ablation_metrics.pdf"

    df.to_csv(csv_path, index=False)

    save_metrics_bar_plot(
        df=df,
        output_path=png_path,
        title="Karate Proposed Model Ablation",
    )

    save_metrics_bar_plot(
        df=df,
        output_path=pdf_path,
        title="Karate Proposed Model Ablation",
    )

    print("\nAblation summary:")
    print(df.to_string(index=False))

    print("\nSaved files:")
    print(f"CSV: {csv_path}")
    print(f"PNG: {png_path}")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_proposed_ablation_karate.py
''',

    "scripts/run_phase4_proposed.py": r'''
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
        "scripts/run_proposed_karate.py",
    ])

    run_command([
        sys.executable,
        "scripts/run_proposed_dblp.py",
        "--repeats",
        "1",
        "--rounds",
        "20",
        "--local-epochs",
        "2",
        "--max-nodes-per-community",
        "80",
    ])

    run_command([
        sys.executable,
        "scripts/run_proposed_ablation_karate.py",
    ])

    run_command([
        sys.executable,
        "-m",
        "pytest",
        "tests/test_proposed_model.py",
        "tests/test_attention.py",
    ])

    print("\nPhase 4 completed successfully.")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_phase4_proposed.py
''',

    "scripts/run_proposed.py": r'''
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
    parser.add_argument(
        "--ablation",
        action="store_true",
    )

    args = parser.parse_args()

    if args.dataset in ["karate", "all"]:
        run([sys.executable, "scripts/run_proposed_karate.py"])

    if args.dataset in ["dblp", "all"]:
        run([sys.executable, "scripts/run_proposed_dblp.py"])

    if args.ablation:
        run([sys.executable, "scripts/run_proposed_ablation_karate.py"])


if __name__ == "__main__":
    main()


# Run command:
# python scripts\run_proposed.py --dataset all --ablation
''',

    "tests/test_attention.py": r'''
from src.federated.attention_aggregation import attention_weights_from_losses


def test_attention_weights_sum_to_one():
    weights = attention_weights_from_losses(
        losses=[1.0, 2.0, 3.0],
        client_sizes=[10, 10, 10],
    )

    assert abs(sum(weights) - 1.0) < 1e-6
    assert len(weights) == 3


def test_lower_loss_gets_higher_weight():
    weights = attention_weights_from_losses(
        losses=[1.0, 3.0],
        client_sizes=[10, 10],
    )

    assert weights[0] > weights[1]


# Run command:
# python -m pytest tests\test_attention.py -v
''',

    "tests/test_proposed_model.py": r'''
import torch

from src.models.proposed_model import ProposedFedGNN
from src.training.proposed_losses import proposed_total_loss


def test_proposed_model_forward_vae():
    model = ProposedFedGNN(
        input_dim=6,
        hidden_dim=8,
        embedding_dim=4,
        use_vae=True,
    )

    x = torch.randn(5, 6)
    adj = torch.eye(5)

    logits, z, mu, logstd = model(x, adj)

    assert logits.shape == (5, 5)
    assert z.shape == (5, 4)
    assert mu.shape == (5, 4)
    assert logstd.shape == (5, 4)


def test_proposed_model_forward_no_vae():
    model = ProposedFedGNN(
        input_dim=6,
        hidden_dim=8,
        embedding_dim=4,
        use_vae=False,
    )

    x = torch.randn(5, 6)
    adj = torch.eye(5)

    logits, z, mu, logstd = model(x, adj)

    assert logits.shape == (5, 5)
    assert z.shape == (5, 4)
    assert mu.shape == (5, 4)
    assert logstd.shape == (5, 4)


def test_proposed_total_loss_runs():
    model = ProposedFedGNN(
        input_dim=6,
        hidden_dim=8,
        embedding_dim=4,
        use_vae=True,
    )

    x = torch.randn(5, 6)
    adj = torch.eye(5)

    logits, z, mu, logstd = model(x, adj)

    loss, components = proposed_total_loss(
        logits=logits,
        adjacency=adj,
        mu=mu,
        logstd=logstd,
        global_center=None,
        use_vae=True,
    )

    assert loss.item() >= 0
    assert "reconstruction_loss" in components
    assert "kl_loss" in components
    assert "alignment_loss" in components


# Run command:
# python -m pytest tests\test_proposed_model.py -v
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

    print("\nPhase 4 files created successfully.")
    print("\nNext commands:")
    print("python -m pytest tests\\test_proposed_model.py -v")
    print("python -m pytest tests\\test_attention.py -v")
    print("python scripts\\run_proposed_karate.py")
    print("python scripts\\run_proposed_dblp.py")
    print("python scripts\\run_proposed_ablation_karate.py")
    print("python scripts\\run_phase4_proposed.py")


if __name__ == "__main__":
    main()


# Run command:
# python scripts\bootstrap_phase4.py