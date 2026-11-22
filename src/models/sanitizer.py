from __future__ import annotations

import torch
from torch import nn


class ResidualSanitizer(nn.Module):
    """
    Lightweight trainable adapter for cached residual features.

    In offline feature mode, z_res is fixed. A GRL adversary cannot remove
    dependency information from a fixed tensor unless a trainable mapping sits
    before the adversary.
    """

    def __init__(self, feature_dim: int, scale: float = 0.1) -> None:
        super().__init__()
        self.scale = float(scale)
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )

    def forward(self, z_res: torch.Tensor) -> torch.Tensor:
        return z_res + self.scale * self.net(z_res)
