from __future__ import annotations

import math

import torch
from torch import nn


class LabelWiseAttention(nn.Module):
    def __init__(self, num_classes: int = 20, feature_dim: int = 256) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.query = nn.Parameter(torch.randn(num_classes, feature_dim) / math.sqrt(feature_dim))

    def forward(
        self,
        features: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 4:
            raise ValueError(f"features must be [B, D, H, W], got {tuple(features.shape)}")
        batch, dim, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        logits = torch.einsum("cd,bnd->bcn", self.query, tokens) / math.sqrt(dim)
        attn = logits.softmax(dim=-1)
        z = torch.einsum("bcn,bnd->bcd", attn, tokens)
        if return_attention:
            return z, attn.view(batch, self.num_classes, height, width)
        return z
