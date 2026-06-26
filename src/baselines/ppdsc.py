from typing import Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans

from src.privacy.randomized_response import perturb_debias_and_square


def top_k_eigen_embedding(matrix: np.ndarray, num_clusters: int) -> np.ndarray:
    """
    Extract top-k eigenvector embedding from a symmetric matrix.
    """
    M = np.asarray(matrix, dtype=np.float32)

    eigvals, eigvecs = np.linalg.eigh(M)

    top_indices = np.argsort(eigvals)[-num_clusters:]
    embeddings = eigvecs[:, top_indices]

    row_norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    embeddings = embeddings / row_norms

    return embeddings.astype(np.float32)


def ppdsc_clustering(
    adjacency: np.ndarray,
    num_clusters: int,
    epsilon: float,
    seed: int = 42,
    diagonal_bias_correction: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Single-layer ppDSC-style baseline.

    This is an adapted version for Karate and DBLP subset because the original ppDSC
    paper is designed for locally distributed multi-layer networks.

    Steps:
        1. Apply randomized response to edges.
        2. Debias the perturbed adjacency matrix.
        3. Build squared ppDSC-style matrix.
        4. Extract top-k eigenvectors.
        5. Run KMeans.
    """
    A_tilde, A_debiased, M, q, q_prime = perturb_debias_and_square(
        adjacency=adjacency,
        epsilon=epsilon,
        seed=seed,
        diagonal_bias_correction=diagonal_bias_correction,
    )

    embeddings = top_k_eigen_embedding(
        matrix=M,
        num_clusters=num_clusters,
    )

    labels = KMeans(
        n_clusters=num_clusters,
        random_state=seed,
        n_init=20,
    ).fit_predict(embeddings)

    info = {
        "epsilon": float(epsilon),
        "q": float(q),
        "q_prime": float(q_prime),
        "num_perturbed_edges": float(A_tilde.sum() / 2.0),
        "debiased_min": float(np.min(A_debiased)),
        "debiased_max": float(np.max(A_debiased)),
    }

    return labels, embeddings, info


# Run command:
# python scripts\run_ppdsc_karate.py
