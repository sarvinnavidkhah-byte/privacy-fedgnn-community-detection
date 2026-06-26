from src.data.load_karate import load_karate
from src.baselines.spectral import spectral_clustering
from src.baselines.louvain import greedy_modularity_baseline


def test_spectral_clustering_runs_on_karate():
    ds = load_karate()
    labels, embeddings = spectral_clustering(ds.adjacency, ds.num_communities)
    assert len(labels) == ds.num_nodes
    assert embeddings.shape[0] == ds.num_nodes


def test_greedy_modularity_runs_on_karate():
    ds = load_karate()
    labels = greedy_modularity_baseline(ds.graph)
    assert len(labels) == ds.num_nodes
