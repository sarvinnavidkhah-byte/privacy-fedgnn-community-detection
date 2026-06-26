import numpy as np


def attention_weights_from_losses(
    losses: list[float],
    client_sizes: list[float] | None = None,
    temperature: float = 1.0,
) -> list[float]:
    """
    Compute attention weights from client losses.

    Lower loss receives higher weight.

    If client_sizes is provided, loss-based attention is multiplied
    by client size importance.
    """
    if len(losses) == 0:
        raise ValueError("losses cannot be empty.")

    values = -temperature * np.asarray(losses, dtype=float)
    values = values - np.max(values)

    weights = np.exp(values)
    weights = weights / (weights.sum() + 1e-12)

    if client_sizes is not None:
        sizes = np.asarray(client_sizes, dtype=float)
        sizes = sizes / (sizes.sum() + 1e-12)

        weights = weights * sizes
        weights = weights / (weights.sum() + 1e-12)

    return weights.tolist()


# Run command:
# python -m pytest tests\test_attention.py -v
