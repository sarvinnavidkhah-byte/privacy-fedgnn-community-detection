"""Federated training wrapper."""
from src.federated.simulator import run_federated_training


def train_fedgnn_ldp(dataset, num_clients=2, rounds=5, local_epochs=10, lr=0.01, noise_std=0.1, clip_norm=1.0):
    return run_federated_training(
        dataset,
        num_clients=num_clients,
        rounds=rounds,
        local_epochs=local_epochs,
        lr=lr,
        use_vae=False,
        use_dp=True,
        clip_norm=clip_norm,
        noise_std=noise_std,
        use_attention=False,
        use_alignment=False,
    )

# Run command:
# No direct run command needed.
