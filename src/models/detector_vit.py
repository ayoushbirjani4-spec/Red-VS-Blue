"""Small ViT for comparison: images upscaled to 32x32, patch size 4.

Uses ViT-Tiny's width (192) and heads (3), but 4 layers instead of 12 by default, because the
full depth is too slow to train on a CPU. Pass depth=12 for the full ViT-Tiny depth.
"""

import torch
from torch import nn
from torch.nn import functional as F


class DetectorViT(nn.Module):
    def __init__(self, dim: int = 192, depth: int = 4, heads: int = 3, size: int = 32, patch: int = 4):
        super().__init__()
        self.size = size
        self.patches = nn.Conv2d(1, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, (size // patch) ** 2 + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=(self.size, self.size), mode="nearest")
        tokens = self.patches(x).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1) + self.pos
        return self.norm(self.encoder(tokens)[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))
