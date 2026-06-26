"""GraphDataset dataclass used across the project."""
from dataclasses import dataclass
from typing import Optional
import numpy as np
import networkx as nx


@dataclass
class GraphDataset:
    name: str
    graph: nx.Graph
    adjacency: np.ndarray
    features: np.ndarray
    labels: Optional[np.ndarray]
    num_communities: int

    @property
    def num_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()

    @property
    def feature_dim(self) -> int:
        return self.features.shape[1]

# Run command:
# No direct run command needed.
