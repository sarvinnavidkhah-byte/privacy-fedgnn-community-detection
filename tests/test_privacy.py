import numpy as np

from src.privacy.randomized_response import (
    epsilon_to_q,
    randomized_response_adjacency,
    bias_correct_adjacency,
    build_ppdsc_matrix,
)


def test_epsilon_to_q():
    q = epsilon_to_q(1.0)
    assert 0.5 < q < 1.0


def test_randomized_response_shape_symmetry():
    adjacency = np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ], dtype=np.float32)

    rr_adjacency, q, q_prime = randomized_response_adjacency(
        adjacency=adjacency,
        epsilon=1.0,
        seed=42,
    )

    assert rr_adjacency.shape == adjacency.shape
    assert np.allclose(rr_adjacency, rr_adjacency.T)
    assert np.allclose(np.diag(rr_adjacency), 0.0)
    assert 0.5 < q < 1.0
    assert q == q_prime


def test_bias_correct_adjacency():
    adjacency = np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ], dtype=np.float32)

    rr_adjacency, q, q_prime = randomized_response_adjacency(
        adjacency=adjacency,
        epsilon=2.0,
        seed=42,
    )

    debiased = bias_correct_adjacency(
        rr_adjacency=rr_adjacency,
        q=q,
        q_prime=q_prime,
    )

    assert debiased.shape == adjacency.shape
    assert np.allclose(debiased, debiased.T)
    assert np.allclose(np.diag(debiased), 0.0)


def test_build_ppdsc_matrix():
    adjacency = np.array([
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
    ], dtype=np.float32)

    rr_adjacency, q, q_prime = randomized_response_adjacency(
        adjacency=adjacency,
        epsilon=2.0,
        seed=42,
    )

    debiased = bias_correct_adjacency(
        rr_adjacency=rr_adjacency,
        q=q,
        q_prime=q_prime,
    )

    matrix = build_ppdsc_matrix(
        debiased_adjacency=debiased,
        rr_adjacency=rr_adjacency,
        q=q,
        q_prime=q_prime,
    )

    assert matrix.shape == adjacency.shape
    assert np.allclose(matrix, matrix.T)


# Run command:
# pytest tests\test_privacy.py
