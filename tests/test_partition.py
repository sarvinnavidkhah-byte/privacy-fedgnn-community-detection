import numpy as np

from src.data.partition import create_client_partitions


def test_iid_partition_assigns_all_nodes_once():
    num_nodes = 20
    partitions = create_client_partitions(
        num_nodes=num_nodes,
        num_clients=4,
        mode="iid",
        seed=42,
    )

    merged = np.concatenate(partitions)

    assert len(merged) == num_nodes
    assert len(np.unique(merged)) == num_nodes
    assert set(merged.tolist()) == set(range(num_nodes))


def test_non_iid_partition_assigns_all_nodes_once():
    num_nodes = 20
    labels = np.array([0] * 10 + [1] * 10)

    partitions = create_client_partitions(
        num_nodes=num_nodes,
        num_clients=4,
        labels=labels,
        mode="non_iid",
        seed=42,
    )

    merged = np.concatenate(partitions)

    assert len(merged) == num_nodes
    assert len(np.unique(merged)) == num_nodes
    assert set(merged.tolist()) == set(range(num_nodes))


# Run command:
# python -m pytest tests\test_partition.py -v
