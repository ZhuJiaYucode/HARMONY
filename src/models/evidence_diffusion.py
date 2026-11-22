from __future__ import annotations

import torch
from torch import nn

from .feature_diffusion import sinusoidal_embedding


class EvidenceVectorDenoiser(nn.Module):
    """Diffusion denoiser over the whole multi-label evidence vector."""

    def __init__(
        self,
        num_classes: int = 20,
        hidden_dim: int = 512,
        layers: int = 4,
        time_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.time_dim = int(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        input_dim = self.num_classes * 5 + self.time_dim
        blocks: list[nn.Module] = []
        last_dim = input_dim
        for _ in range(max(int(layers) - 1, 1)):
            blocks.extend(
                [
                    nn.Linear(last_dim, int(hidden_dim)),
                    nn.LayerNorm(int(hidden_dim)),
                    nn.SiLU(),
                    nn.Dropout(float(dropout)),
                ]
            )
            last_dim = int(hidden_dim)
        out = nn.Linear(last_dim, self.num_classes)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        blocks.append(out)
        self.net = nn.Sequential(*blocks)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
        observed_mask: torch.Tensor,
        class_prior: torch.Tensor,
        tail_mask: torch.Tensor,
    ) -> torch.Tensor:
        if x_t.shape != condition.shape:
            raise ValueError("x_t and condition must share shape [B, C]")
        prior = class_prior.to(device=x_t.device, dtype=x_t.dtype).view(1, -1).expand_as(x_t)
        tail = tail_mask.to(device=x_t.device, dtype=x_t.dtype).view(1, -1).expand_as(x_t)
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_dim).to(dtype=x_t.dtype))
        inputs = torch.cat([x_t, condition, observed_mask, prior, tail, t_emb], dim=-1)
        return self.net(inputs)
