import torch

from src.privacy.ldp import (
    state_update_global_norm,
    clip_model_update,
    add_gaussian_noise_to_update,
    apply_ldp_to_update,
)


def test_state_update_global_norm():
    update = {
        "w": torch.tensor([3.0, 4.0]),
    }

    norm = state_update_global_norm(update)

    assert abs(float(norm) - 5.0) < 1e-5


def test_clip_model_update():
    update = {
        "w": torch.tensor([3.0, 4.0]),
    }

    clipped = clip_model_update(
        update_state=update,
        clipping_norm=1.0,
    )

    norm = state_update_global_norm(clipped)

    assert float(norm) <= 1.0001


def test_add_gaussian_noise_no_noise():
    update = {
        "w": torch.tensor([1.0, 2.0]),
    }

    noisy = add_gaussian_noise_to_update(
        update_state=update,
        clipping_norm=1.0,
        noise_multiplier=0.0,
        seed=42,
    )

    assert torch.allclose(noisy["w"], update["w"])


def test_apply_ldp_to_update_shape():
    update = {
        "w": torch.tensor([1.0, 2.0, 3.0]),
        "b": torch.tensor([1.0]),
    }

    protected = apply_ldp_to_update(
        update_state=update,
        clipping_norm=1.0,
        noise_multiplier=0.1,
        seed=42,
    )

    assert protected["w"].shape == update["w"].shape
    assert protected["b"].shape == update["b"].shape


# Run command:
# python -m pytest tests\test_ldp.py -v
