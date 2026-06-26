"""Karate Club dataset loader."""
from pathlib import Path
import zipfile
import io
import pandas as pd
import numpy as np
import networkx as nx
from src.data.features import build_structural_features
from src.data.graph_dataset import GraphDataset


def _load_from_raw_zip(zip_path: Path, add_identity_features: bool) -> GraphDataset | None:
    if not zip_path.exists():
        return None
    with zipfile.ZipFile(zip_path, "r") as outer:
        inner_name = "78.csv.zip" if "78.csv.zip" in outer.namelist() else outer.namelist()[0]
        inner_bytes = outer.read(inner_name)
    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner:
        edges = pd.read_csv(inner.open("edges.csv"), comment="#", header=None, names=["source", "target"])
        nodes = pd.read_csv(inner.open("nodes.csv"), comment="#", header=None, names=["index", "name", "groups", "pos"])
    graph = nx.Graph()
    graph.add_nodes_from(nodes["index"].astype(int).tolist())
    graph.add_edges_from(edges[["source", "target"]].astype(int).itertuples(index=False, name=None))
    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    labels = nodes.sort_values("index")["groups"].astype(int).to_numpy() - 1
    adjacency = nx.to_numpy_array(graph, nodelist=list(range(graph.number_of_nodes())), dtype=np.float32, weight=None)
    features = build_structural_features(graph, add_identity=add_identity_features)
    return GraphDataset("karate", graph, adjacency, features, labels, int(len(np.unique(labels))))


def load_karate(add_identity_features: bool = True, raw_zip_path: str | Path | None = None) -> GraphDataset:
    if raw_zip_path is None:
        raw_zip_path = Path("data/raw/karate/Karate Club.zip")
    raw = _load_from_raw_zip(Path(raw_zip_path), add_identity_features)
    if raw is not None:
        return raw
    graph = nx.karate_club_graph()
    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    labels = np.array([0 if graph.nodes[n].get("club") == "Mr. Hi" else 1 for n in graph.nodes()], dtype=int)
    adjacency = nx.to_numpy_array(graph, nodelist=list(range(graph.number_of_nodes())), dtype=np.float32, weight=None)
    features = build_structural_features(graph, add_identity=add_identity_features)
    return GraphDataset("karate", graph, adjacency, features, labels, 2)


if __name__ == "__main__":
    ds = load_karate()
    print(ds)
    print("Nodes:", ds.num_nodes, "Edges:", ds.num_edges, "Features:", ds.features.shape)

# Run command:
# python src/data/load_karate.py
