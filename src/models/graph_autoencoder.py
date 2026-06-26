import torch
from torch import nn

from src.models.gcn import GCNEncoder


class GraphAutoEncoder(nn.Module):
    """
    GCN-based graph autoencoder.

    Encoder:
        GCN

    Decoder:
        sigmoid(Z Z^T)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        embedding_dim: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = GCNEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

    def encode(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, norm_adj)

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return z @ z.T

    def forward(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, norm_adj)
        logits = self.decode_logits(z)
        return logits, z


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
