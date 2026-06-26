from typing import Dict
import torch


def state_update_global_norm(update_state: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Compute global L2 norm of a model update dictionary.
    """
    squared_norm = torch.tensor(0.0)

    for value in update_state.values():
        squared_norm += torch.sum(value.float() ** 2).cpu()

    return torch.sqrt(squared_norm + 1e-12)


def clip_model_update(
    update_state: Dict[str, torch.Tensor],
    clipping_norm: float,
) -> Dict[str, torch.Tensor]:
    """
    Clip a model update using global L2 norm.
    """
    if clipping_norm <= 0:
        raise ValueError("clipping_norm must be positive.")

    global_norm = state_update_global_norm(update_state)
    scale = min(1.0, clipping_norm / float(global_norm + 1e-12))

    clipped = {
        key: value * scale
        for key, value in update_state.items()
    }

    return clipped


def add_gaussian_noise_to_update(
    update_state: Dict[str, torch.Tensor],
    clipping_norm: float,
    noise_multiplier: float,
    seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Add Gaussian noise to a clipped model update.

    noise_std = noise_multiplier * clipping_norm
    """
    if noise_multiplier < 0:
        raise ValueError("noise_multiplier must be non-negative.")

    if noise_multiplier == 0:
        return {
            key: value.clone()
            for key, value in update_state.items()
        }

    generator = torch.Generator(device="cpu")

    if seed is not None:
        generator.manual_seed(seed)

    noise_std = noise_multiplier * clipping_norm

    noisy_update = {}

    for key, value in update_state.items():
        value_cpu = value.detach().cpu()
        noise = torch.randn(
            value_cpu.shape,
            generator=generator,
            dtype=value_cpu.dtype,
        ) * noise_std

        noisy_update[key] = value_cpu + noise

    return noisy_update


def apply_ldp_to_update(
    update_state: Dict[str, torch.Tensor],
    clipping_norm: float,
    noise_multiplier: float,
    seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Apply local differential privacy style protection:
    1. Clip update
    2. Add Gaussian noise
    """
    clipped_update = clip_model_update(
        update_state=update_state,
        clipping_norm=clipping_norm,
    )

    noisy_update = add_gaussian_noise_to_update(
        update_state=clipped_update,
        clipping_norm=clipping_norm,
        noise_multiplier=noise_multiplier,
        seed=seed,
    )

    return noisy_update


# Run command:
# python -m pytest tests\test_ldp.py -v
