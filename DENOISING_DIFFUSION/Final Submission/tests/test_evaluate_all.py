"""Check sliding-window reconstruction without trained checkpoints."""

import numpy as np
import pytest
import torch

from src.evaluate_all import infer_full_image


class IdentityVAE(torch.nn.Module):
    def forward(self, x):
        return x, None, None


@pytest.mark.parametrize("is_vae", [False, True])
def test_identity_recovers_image_across_overlapping_patches(is_vae):
    # Different patch ranges and an off-stride final row and column.
    image = np.linspace(0.2, 0.8, 7 * 9, dtype=np.float32).reshape(7, 9)
    model = IdentityVAE() if is_vae else torch.nn.Identity()
    result = infer_full_image(model, image, "cpu", patch_size=4, stride=2, is_vae=is_vae)
    np.testing.assert_allclose(result, image, atol=1e-6)


def test_constant_patch_uses_unscaled_prediction():
    # Training skips normalization when the dirty patch has no range.
    image = np.full((4, 4), 0.3, dtype=np.float32)
    result = infer_full_image(torch.nn.Sigmoid(), image, "cpu", patch_size=4)
    np.testing.assert_allclose(result, 1 / (1 + np.exp(-image)), atol=1e-6)
