"""Simple dense GraphSAGE implementation."""
import torch
from torch import nn


class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim * 2, out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        neigh = adj_norm @ x
        return self.linear(torch.cat([x, neigh], dim=1))


class GraphSAGEEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, out_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.layer1 = GraphSAGELayer(in_dim, hidden_dim)
        self.layer2 = GraphSAGELayer(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = self.activation(self.layer1(x, adj_norm))
        h = self.dropout(h)
        return self.layer2(h, adj_norm)

# Run command:
# python -c "import torch; from src.models.graphsage import GraphSAGEEncoder; print(GraphSAGEEncoder(4)(torch.randn(5,4), torch.eye(5)).shape)"
