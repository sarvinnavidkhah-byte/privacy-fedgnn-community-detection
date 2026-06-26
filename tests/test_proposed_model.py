import torch

from src.models.proposed_model import ProposedFedGNN
from src.training.proposed_losses import proposed_total_loss


def test_proposed_model_forward_vae():
    model = ProposedFedGNN(
        input_dim=6,
        hidden_dim=8,
        embedding_dim=4,
        use_vae=True,
    )

    x = torch.randn(5, 6)
    adj = torch.eye(5)

    logits, z, mu, logstd = model(x, adj)

    assert logits.shape == (5, 5)
    assert z.shape == (5, 4)
    assert mu.shape == (5, 4)
    assert logstd.shape == (5, 4)


def test_proposed_model_forward_no_vae():
    model = ProposedFedGNN(
        input_dim=6,
        hidden_dim=8,
        embedding_dim=4,
        use_vae=False,
    )

    x = torch.randn(5, 6)
    adj = torch.eye(5)

    logits, z, mu, logstd = model(x, adj)

    assert logits.shape == (5, 5)
    assert z.shape == (5, 4)
    assert mu.shape == (5, 4)
    assert logstd.shape == (5, 4)


def test_proposed_total_loss_runs():
    model = ProposedFedGNN(
        input_dim=6,
        hidden_dim=8,
        embedding_dim=4,
        use_vae=True,
    )

    x = torch.randn(5, 6)
    adj = torch.eye(5)

    logits, z, mu, logstd = model(x, adj)

    loss, components = proposed_total_loss(
        logits=logits,
        adjacency=adj,
        mu=mu,
        logstd=logstd,
        global_center=None,
        use_vae=True,
    )

    assert loss.item() >= 0
    assert "reconstruction_loss" in components
    assert "kl_loss" in components
    assert "alignment_loss" in components


# Run command:
# python -m pytest tests\test_proposed_model.py -v
