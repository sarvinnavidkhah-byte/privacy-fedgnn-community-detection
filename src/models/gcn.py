import torch
from torch import nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """
    Simple dense GCN layer:
        H = A_norm X W
    """

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        return norm_adj @ self.linear(x)


class GCNEncoder(nn.Module):
    """
    Two-layer GCN encoder.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        embedding_dim: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gcn1 = GCNLayer(input_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, embedding_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        h = self.gcn1(x, norm_adj)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        z = self.gcn2(h, norm_adj)
        return z


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
