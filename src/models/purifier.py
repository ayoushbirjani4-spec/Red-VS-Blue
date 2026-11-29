"""Denoising autoencoder that tries to remove small perturbations before classification."""

import torch
from torch import nn


class Purifier(nn.Module):
    """Predicts a correction to add to the input.

    The output isn't clamped to [0, 1] on purpose. Many flow features are exactly 0, and a clamp
    has zero gradient there. That would hide gradients from attacks and make the purifier look
    more robust than it is.
    """

    def __init__(self, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(width * 2, width, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(width, 1, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)  # start as the identity
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)
