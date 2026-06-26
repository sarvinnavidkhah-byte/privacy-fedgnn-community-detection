import torch
from torch import nn

from src.models.gcn import GCNEncoder
from src.models.vgae import VGAEEncoder


class ProposedFedGNN(nn.Module):
    """
    Proposed model.

    Components:
    - GCN encoder
    - Optional VAE latent sampling
    - Inner-product adjacency reconstruction decoder
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        embedding_dim: int = 16,
        dropout: float = 0.2,
        use_vae: bool = True,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.dropout = dropout
        self.use_vae = use_vae

        if use_vae:
            self.encoder = VGAEEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim,
                dropout=dropout,
            )
        else:
            self.encoder = GCNEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim,
                dropout=dropout,
            )

    def encode(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_vae:
            mu, logstd = self.encoder(x, norm_adj)
            return mu, logstd

        z = self.encoder(x, norm_adj)
        logstd = torch.zeros_like(z)
        return z, logstd

    def reparameterize(
        self,
        mu: torch.Tensor,
        logstd: torch.Tensor,
    ) -> torch.Tensor:
        if self.training and self.use_vae:
            eps = torch.randn_like(logstd)
            return mu + eps * torch.exp(logstd)

        return mu

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return z @ z.T

    def forward(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logstd = self.encode(x, norm_adj)
        z = self.reparameterize(mu, logstd)
        logits = self.decode_logits(z)

        return logits, z, mu, logstd

    def embedding(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> torch.Tensor:
        self.eval()

        with torch.no_grad():
            mu, _ = self.encode(x, norm_adj)

        return mu


# Run command:
# python -m pytest tests\test_proposed_model.py -v
