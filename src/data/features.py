"""Feature-building utilities for graph datasets."""
import numpy as np
import networkx as nx


def minmax_normalize(values: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    min_value = np.min(values)
    max_value = np.max(values)
    if abs(max_value - min_value) < 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - min_value) / (max_value - min_value)


def build_structural_features(graph: nx.Graph, add_identity: bool = False) -> np.ndarray:
    nodes = list(graph.nodes())
    degree = np.array([graph.degree(n) for n in nodes], dtype=float)
    clustering_dict = nx.clustering(graph)
    clustering = np.array([clustering_dict[n] for n in nodes], dtype=float)
    try:
        core_dict = nx.core_number(graph)
        core = np.array([core_dict[n] for n in nodes], dtype=float)
    except nx.NetworkXError:
        core = np.zeros(len(nodes), dtype=float)
    try:
        pagerank_dict = nx.pagerank(graph, max_iter=200)
        pagerank = np.array([pagerank_dict[n] for n in nodes], dtype=float)
    except Exception:
        pagerank = np.zeros(len(nodes), dtype=float)
    features = np.column_stack([
        minmax_normalize(degree),
        minmax_normalize(clustering),
        minmax_normalize(core),
        minmax_normalize(pagerank),
    ])
    if add_identity:
        features = np.concatenate([features, np.eye(graph.number_of_nodes(), dtype=float)], axis=1)
    return features.astype(np.float32)

# Run command:
# python -c "import networkx as nx; from src.data.features import build_structural_features; print(build_structural_features(nx.karate_club_graph()).shape)"
