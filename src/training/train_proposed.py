"""Proposed model training wrapper."""
from src.federated.simulator import run_federated_training


def train_proposed(dataset, num_clients=2, rounds=5, local_epochs=10, lr=0.01, use_alignment=True, use_vae=True, use_attention=True, use_dp=True, noise_std=0.05, clip_norm=1.0):
    return run_federated_training(
        dataset,
        num_clients=num_clients,
        rounds=rounds,
        local_epochs=local_epochs,
        lr=lr,
        use_vae=use_vae,
        use_dp=use_dp,
        noise_std=noise_std,
        clip_norm=clip_norm,
        use_attention=use_attention,
        use_alignment=use_alignment,
    )

# Run command:
# No direct run command needed.
