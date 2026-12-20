"""A short final batch should contribute only its share of the epoch loss."""

import pytest
import torch

from src.training import diffusion


class PredictCondition(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, x, t):
        return self.scale * x[:, :1]


@pytest.mark.parametrize("train", [False, True])
def test_epoch_loss_weights_each_patch_equally(monkeypatch, train):
    monkeypatch.setattr(diffusion, "DiffusionUNet", PredictCondition)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    trainer = diffusion.DenoisingDiffusion(device="cpu", lr=0.0)

    # The condition maps from [0, 1] to [-1, 1]. With zero target noise,
    # the five one-pixel patches have squared errors [0, 0, 0, 0, 1].
    patches = torch.full((5, 2, 1, 1), 0.5)
    patches[-1, 0] = 1.0

    assert trainer._epoch_loss([patches], train=train) == pytest.approx(0.2)
    assert trainer._epoch_loss(patches.split(4), train=train) == pytest.approx(0.2)
