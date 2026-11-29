"""Red's AdvGAN-style generator: a small U-Net conditioned on the attack family."""

import torch
from torch import nn


def perturb(
    raw: torch.Tensor, x: torch.Tensor, mask: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """delta = eps * tanh(raw) * M, then x_adv = clip(x + delta, 0, 1). Returns (x_adv, delta)."""
    delta = eps * torch.tanh(raw) * mask
    return (x + delta).clamp(0, 1), delta


class Generator(nn.Module):
    def __init__(self, n_families: int, width: int = 32):
        super().__init__()
        self.condition = nn.Embedding(n_families, 64)
        self.enc1 = self._block(2, width)
        self.enc2 = self._block(width, width * 2, stride=2)  # 4x4
        self.enc3 = self._block(width * 2, width * 4, stride=2)  # 2x2
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = self._block(width * 4, width * 2)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = self._block(width * 2, width)
        self.out = nn.Conv2d(width, 1, 3, padding=1)

    @staticmethod
    def _block(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1), nn.GroupNorm(4, c_out), nn.ReLU()
        )

    def forward(self, x: torch.Tensor, family: torch.Tensor) -> torch.Tensor:
        """Return the unbounded output, G(x, c) in the spec. `perturb` applies the budget."""
        cond = self.condition(family).view(-1, 1, 8, 8)
        e1 = self.enc1(torch.cat([x, cond], dim=1))
        e2 = self.enc2(e1)
        d2 = self.dec2(torch.cat([self.up2(self.enc3(e2)), e2], dim=1))
        return self.out(self.dec1(torch.cat([self.up1(d2), e1], dim=1)))
