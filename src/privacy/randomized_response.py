import numpy as np


def epsilon_to_q(epsilon: float) -> float:
    """
    Convert privacy budget epsilon to symmetric randomized-response probability.

    q = q_prime = exp(epsilon) / (1 + exp(epsilon))
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    if epsilon > 50:
        return 1.0

    exp_eps = np.exp(epsilon)
    return float(exp_eps / (1.0 + exp_eps))


def validate_privacy_parameters(q: float, q_prime: float) -> None:
    """
    Validate randomized-response probabilities.
    """
    if not (0.0 <= q <= 1.0):
        raise ValueError("q must be between 0 and 1.")

    if not (0.0 <= q_prime <= 1.0):
        raise ValueError("q_prime must be between 0 and 1.")

    if q + q_prime <= 1.0:
        raise ValueError("q + q_prime must be greater than 1 for debiasing.")


def randomized_response_adjacency(
    adjacency: np.ndarray,
    epsilon: float | None = None,
    q: float | None = None,
    q_prime: float | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Apply randomized response to an undirected binary adjacency matrix.

    If A_ij = 1:
        A_tilde_ij remains 1 with probability q.

    If A_ij = 0:
        A_tilde_ij remains 0 with probability q_prime,
        so it flips to 1 with probability 1 - q_prime.

    Returns:
        perturbed adjacency, q, q_prime
    """
    if epsilon is not None:
        q = epsilon_to_q(epsilon)
        q_prime = q

    if q is None or q_prime is None:
        raise ValueError("Provide either epsilon or both q and q_prime.")

    validate_privacy_parameters(q, q_prime)

    rng = np.random.default_rng(seed)

    A = np.asarray(adjacency, dtype=np.float32)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("adjacency must be a square matrix.")

    A = (A > 0).astype(np.int8)
    np.fill_diagonal(A, 0)

    n = A.shape[0]
    upper_i, upper_j = np.triu_indices(n, k=1)
    original_values = A[upper_i, upper_j]

    prob_one = np.where(original_values == 1, q, 1.0 - q_prime)
    sampled_edges = (rng.random(len(prob_one)) < prob_one).astype(np.float32)

    A_tilde = np.zeros((n, n), dtype=np.float32)
    A_tilde[upper_i, upper_j] = sampled_edges
    A_tilde[upper_j, upper_i] = sampled_edges
    np.fill_diagonal(A_tilde, 0.0)

    return A_tilde, float(q), float(q_prime)


def bias_correct_adjacency(
    rr_adjacency: np.ndarray,
    q: float,
    q_prime: float,
) -> np.ndarray:
    """
    Debias randomized-response adjacency matrix.

    E[A_tilde_ij] = P_ij * (q + q_prime - 1) + (1 - q_prime)

    Therefore:
    P_hat_ij = (A_tilde_ij - (1 - q_prime)) / (q + q_prime - 1)
    """
    validate_privacy_parameters(q, q_prime)

    A_tilde = np.asarray(rr_adjacency, dtype=np.float32)
    denominator = q + q_prime - 1.0

    A_debiased = (A_tilde - (1.0 - q_prime)) / denominator
    np.fill_diagonal(A_debiased, 0.0)

    A_debiased = 0.5 * (A_debiased + A_debiased.T)

    return A_debiased.astype(np.float32)


def build_ppdsc_matrix(
    debiased_adjacency: np.ndarray,
    rr_adjacency: np.ndarray,
    q: float,
    q_prime: float,
    diagonal_bias_correction: bool = True,
) -> np.ndarray:
    """
    Build ppDSC-style squared matrix.

    For the single-layer adaptation:
        M = A_debiased^2 / n

    Optional diagonal correction follows the ppDSC idea:
        subtract q_prime^2 * degree_tilde_i / (n * (q + q_prime - 1)^2)
        from the diagonal.
    """
    A_debiased = np.asarray(debiased_adjacency, dtype=np.float32)
    A_tilde = np.asarray(rr_adjacency, dtype=np.float32)

    n = A_debiased.shape[0]
    denominator = q + q_prime - 1.0

    M = (A_debiased @ A_debiased) / max(n, 1)

    if diagonal_bias_correction:
        rr_degrees = A_tilde.sum(axis=1)
        correction = (q_prime ** 2) * rr_degrees / (max(n, 1) * (denominator ** 2))
        diag_idx = np.diag_indices(n)
        M[diag_idx] = M[diag_idx] - correction

    M = 0.5 * (M + M.T)

    return M.astype(np.float32)


def perturb_debias_and_square(
    adjacency: np.ndarray,
    epsilon: float,
    seed: int | None = None,
    diagonal_bias_correction: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Complete privacy pipeline:
        adjacency
        -> randomized response
        -> debiased adjacency
        -> ppDSC squared matrix
    """
    A_tilde, q, q_prime = randomized_response_adjacency(
        adjacency=adjacency,
        epsilon=epsilon,
        seed=seed,
    )

    A_debiased = bias_correct_adjacency(
        rr_adjacency=A_tilde,
        q=q,
        q_prime=q_prime,
    )

    M = build_ppdsc_matrix(
        debiased_adjacency=A_debiased,
        rr_adjacency=A_tilde,
        q=q,
        q_prime=q_prime,
        diagonal_bias_correction=diagonal_bias_correction,
    )

    return A_tilde, A_debiased, M, q, q_prime


# Run command:
# python -m pytest tests\test_privacy.py
