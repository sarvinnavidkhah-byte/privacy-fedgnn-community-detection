import torch
from torch import nn
import torch.nn.functional as F

from src.models.gcn import GCNLayer


class VGAEEncoder(nn.Module):
    """
    Variational GCN encoder.

    Produces:
        mu
        logstd
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        embedding_dim: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.gcn_hidden = GCNLayer(input_dim, hidden_dim)
        self.gcn_mu = GCNLayer(hidden_dim, embedding_dim)
        self.gcn_logstd = GCNLayer(hidden_dim, embedding_dim)

        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.gcn_hidden(x, norm_adj)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        mu = self.gcn_mu(h, norm_adj)
        logstd = self.gcn_logstd(h, norm_adj)
        logstd = torch.clamp(logstd, min=-10.0, max=10.0)

        return mu, logstd


# Run command:
# python -m pytest tests\test_proposed_model.py -v
