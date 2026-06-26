import numpy as np
import torch


def normalize_adjacency_dense(adjacency, add_self_loops: bool = True):
    """
    Symmetric normalized adjacency:
        D^-1/2 A D^-1/2

    Supports both NumPy arrays and PyTorch tensors.
    """
    if isinstance(adjacency, torch.Tensor):
        A = adjacency.float()

        if add_self_loops:
            A = A + torch.eye(A.shape[0], device=A.device, dtype=A.dtype)

        degree = torch.sum(A, dim=1)
        degree_inv_sqrt = torch.pow(degree + 1e-12, -0.5)
        D_inv_sqrt = torch.diag(degree_inv_sqrt)

        return D_inv_sqrt @ A @ D_inv_sqrt

    A = np.asarray(adjacency, dtype=np.float32)

    if add_self_loops:
        A = A + np.eye(A.shape[0], dtype=np.float32)

    degree = A.sum(axis=1)
    degree_inv_sqrt = np.power(degree + 1e-12, -0.5)

    return degree_inv_sqrt[:, None] * A * degree_inv_sqrt[None, :]


# Run command:
# python -m pytest tests\test_proposed_model.py -v
