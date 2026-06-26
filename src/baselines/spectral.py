"""Spectral clustering baseline."""
from typing import Tuple
import numpy as np
from sklearn.cluster import KMeans
from src.utils.sparse import normalize_adjacency_dense


def spectral_clustering(adjacency: np.ndarray, num_clusters: int, seed: int = 42, normalize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Run spectral clustering.

    For ordinary non-negative adjacency matrices, use normalized adjacency.
    For debiased privacy matrices that may contain negative entries, set normalize=False.
    """
    A = adjacency.astype(float)
    if normalize and np.min(A) >= 0:
        S = normalize_adjacency_dense(A, add_self_loops=True)
    else:
        S = (A + A.T) / 2.0
    S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
    eigvals, eigvecs = np.linalg.eigh(S)
    top_indices = np.argsort(eigvals)[-num_clusters:]
    embeddings = eigvecs[:, top_indices]
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
    labels = KMeans(n_clusters=num_clusters, random_state=seed, n_init=20).fit_predict(embeddings)
    return labels, embeddings

# Run command:
# python -c "from src.data.load_karate import load_karate; from src.baselines.spectral import spectral_clustering; ds=load_karate(); print(spectral_clustering(ds.adjacency,2)[0])"
