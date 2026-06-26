"""Clustering helper functions."""
import numpy as np
from sklearn.cluster import KMeans


def kmeans_cluster(embeddings: np.ndarray, num_clusters: int, seed: int = 42) -> np.ndarray:
    model = KMeans(n_clusters=num_clusters, random_state=seed, n_init=20)
    return model.fit_predict(embeddings)

# Run command:
# python -c "import numpy as np; from src.evaluation.clustering import kmeans_cluster; print(kmeans_cluster(np.random.randn(10,2),2))"
