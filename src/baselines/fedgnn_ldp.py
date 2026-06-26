"""FedGNN + local differential privacy baseline."""
from src.training.train_federated import train_fedgnn_ldp
from src.evaluation.clustering import kmeans_cluster


def fedgnn_ldp_clustering(dataset, num_clients=2, rounds=5, local_epochs=10, lr=0.01, noise_std=0.1, clip_norm=1.0, seed=42):
    embeddings, history = train_fedgnn_ldp(dataset, num_clients, rounds, local_epochs, lr, noise_std, clip_norm)
    labels = kmeans_cluster(embeddings, dataset.num_communities, seed=seed)
    return labels, embeddings, history

# Run command:
# No direct run command needed.
