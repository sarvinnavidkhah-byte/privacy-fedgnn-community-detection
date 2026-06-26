"""Centralized GAE/VGAE baseline wrapper."""
from src.training.train_centralized import train_centralized_autoencoder
from src.evaluation.clustering import kmeans_cluster


def centralized_gae_clustering(dataset, model_type: str = "gae", epochs: int = 100, lr: float = 0.01, seed: int = 42):
    _, embeddings = train_centralized_autoencoder(dataset, model_type=model_type, epochs=epochs, lr=lr, seed=seed)
    labels = kmeans_cluster(embeddings, dataset.num_communities, seed=seed)
    return labels, embeddings

# Run command:
# No direct run command needed.
