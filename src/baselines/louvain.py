"""Greedy modularity community detection baseline."""
import numpy as np
import networkx as nx


def greedy_modularity_baseline(graph: nx.Graph) -> np.ndarray:
    communities = nx.algorithms.community.greedy_modularity_communities(graph)
    labels = np.zeros(graph.number_of_nodes(), dtype=int)
    for cid, nodes in enumerate(communities):
        for node in nodes:
            labels[int(node)] = cid
    return labels

# Run command:
# python -c "from src.data.load_karate import load_karate; from src.baselines.louvain import greedy_modularity_baseline; print(greedy_modularity_baseline(load_karate().graph))"
