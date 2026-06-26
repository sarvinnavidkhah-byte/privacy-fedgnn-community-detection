"""Centralized GAE/VGAE training."""
import numpy as np
import torch
from src.models.graph_autoencoder import GraphAutoEncoder
from src.models.vgae import VGAE
from src.training.losses import reconstruction_loss, vgae_loss
from src.utils.sparse import normalize_adjacency_dense


def train_centralized_autoencoder(dataset, model_type: str = "gae", epochs: int = 100, lr: float = 0.01, seed: int = 42):
    torch.manual_seed(seed)
    x = torch.tensor(dataset.features, dtype=torch.float32)
    adj = torch.tensor(dataset.adjacency, dtype=torch.float32)
    adj_norm = torch.tensor(normalize_adjacency_dense(dataset.adjacency), dtype=torch.float32)
    if model_type == "vgae":
        model = VGAE(dataset.feature_dim, hidden_dim=64, latent_dim=16)
    else:
        model = GraphAutoEncoder(dataset.feature_dim, hidden_dim=64, out_dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        output = model(x, adj_norm)
        if model_type == "vgae":
            _, recon, mu, logstd = output
            loss = vgae_loss(recon, adj, mu, logstd)
        else:
            _, recon = output
            loss = reconstruction_loss(recon, adj)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        z = model(x, adj_norm)[0].detach().cpu().numpy()
    return model, z

# Run command:
# No direct run command needed.
