from src.data.load_karate import load_karate


def test_karate_loader_basic_properties():
    dataset = load_karate(add_identity_features=True)
    assert dataset.name == "karate"
    assert dataset.num_nodes == 34
    assert dataset.num_edges == 78
    assert dataset.labels is not None
    assert dataset.num_communities == 2
    assert dataset.adjacency.shape == (34, 34)
