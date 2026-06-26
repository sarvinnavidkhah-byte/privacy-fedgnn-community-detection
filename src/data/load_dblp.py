# src/data/load_dblp.py

import gzip
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Set, Tuple

import networkx as nx
import numpy as np

from src.data.features import build_structural_features
from src.data.graph_dataset import GraphDataset


def read_dblp_communities(
    community_path: str | Path,
    num_communities: int = 5,
    max_nodes_per_community: int = 300,
    seed: int = 42,
) -> Tuple[Dict[int, int], Set[int]]:
    """
    Read DBLP community file and create clean non-overlapping labels.

    We select the first N communities from top5000 file.
    Nodes appearing in more than one selected community are removed
    to keep evaluation simple and clean.
    """
    random.seed(seed)
    community_path = Path(community_path)

    selected_communities: List[List[int]] = []

    with gzip.open(community_path, "rt", encoding="utf-8") as f:
        for line in f:
            nodes = [int(x) for x in line.strip().split()]
            if len(nodes) == 0:
                continue

            if len(nodes) > max_nodes_per_community:
                nodes = random.sample(nodes, max_nodes_per_community)

            selected_communities.append(nodes)

            if len(selected_communities) >= num_communities:
                break

    node_counter = Counter()
    for community in selected_communities:
        node_counter.update(community)

    clean_node_to_label: Dict[int, int] = {}

    for label, community in enumerate(selected_communities):
        for node in community:
            if node_counter[node] == 1:
                clean_node_to_label[node] = label

    selected_nodes = set(clean_node_to_label.keys())

    return clean_node_to_label, selected_nodes


def build_dblp_subgraph(
    edge_path: str | Path,
    node_to_label: Dict[int, int],
    selected_nodes: Set[int],
) -> GraphDataset:
    """
    Stream DBLP edges and build an induced subgraph from selected nodes.
    """
    edge_path = Path(edge_path)

    graph_original = nx.Graph()
    graph_original.add_nodes_from(selected_nodes)

    with gzip.open(edge_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue

            parts = line.strip().split()
            if len(parts) < 2:
                continue

            u = int(parts[0])
            v = int(parts[1])

            if u in selected_nodes and v in selected_nodes:
                graph_original.add_edge(u, v)

    # Remove isolated nodes because they do not help community detection.
    isolated_nodes = list(nx.isolates(graph_original))
    graph_original.remove_nodes_from(isolated_nodes)

    remaining_nodes = sorted(graph_original.nodes())

    # Relabel nodes to 0..n-1
    mapping = {old_id: new_id for new_id, old_id in enumerate(remaining_nodes)}
    graph = nx.relabel_nodes(graph_original, mapping)

    labels = np.array([node_to_label[old_id] for old_id in remaining_nodes], dtype=int)

    adjacency = nx.to_numpy_array(
        graph,
        nodelist=list(range(graph.number_of_nodes())),
        dtype=np.float32,
    )

    features = build_structural_features(graph, add_identity=False)

    num_communities = len(np.unique(labels))

    return GraphDataset(
        name="dblp_subset",
        graph=graph,
        adjacency=adjacency,
        features=features,
        labels=labels,
        num_communities=num_communities,
    )


def load_dblp_subset(
    raw_dir: str | Path = "data/raw/dblp",
    num_communities: int = 5,
    max_nodes_per_community: int = 300,
    seed: int = 42,
) -> GraphDataset:
    """
    Load a manageable DBLP subset from raw .gz files.

    Required files:
    - com-dblp.ungraph.txt.gz
    - com-dblp.top5000.cmty.txt.gz
    """
    raw_dir = Path(raw_dir)

    edge_path = raw_dir / "com-dblp.ungraph.txt.gz"
    community_path = raw_dir / "com-dblp.top5000.cmty.txt.gz"

    if not edge_path.exists():
        raise FileNotFoundError(f"Missing DBLP edge file: {edge_path}")

    if not community_path.exists():
        raise
    FileNotFoundError(f"Missing DBLP community file: {community_path}")

    node_to_label, selected_nodes = read_dblp_communities(
        community_path=community_path,
        num_communities=num_communities,
        max_nodes_per_community=max_nodes_per_community,
        seed=seed,
    )

    dataset = build_dblp_subgraph(
        edge_path=edge_path,
        node_to_label=node_to_label,
        selected_nodes=selected_nodes,
    )

    return dataset


if __name__ == "__main__":
    dataset = load_dblp_subset()
    print(dataset)
    print("Nodes:", dataset.num_nodes)
    print("Edges:", dataset.num_edges)
    print("Features:", dataset.features.shape)
    print("Communities:", dataset.num_communities)
    print("Label counts:", np.bincount(dataset.labels))


# Run command:
# python src\data\load_dblp.py