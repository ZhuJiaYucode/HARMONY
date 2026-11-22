from __future__ import annotations

import torch
from torch import nn


class ClassSpecificLinear(nn.Module):
    """Per-class linear classifier for label-wise features [B, C, D]."""

    def __init__(self, num_classes: int, feature_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, feature_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (z * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)
