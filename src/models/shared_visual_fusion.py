from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("positive initializers must be greater than zero")
    return math.log(math.expm1(value))


class SharedVisualFusion(nn.Module):
    """Four-scalar fusion for two independently trained visual classifiers."""

    def __init__(
        self,
        *,
        anchor_weight: float = 0.5,
        auxiliary_weight: float = 0.5,
        bias: float = 0.0,
        temperature: float = 1.0,
        minimum_scale: float = 1.0e-4,
    ) -> None:
        super().__init__()
        if minimum_scale <= 0.0:
            raise ValueError("minimum_scale must be positive")
        self.minimum_scale = float(minimum_scale)
        self.raw_anchor_weight = nn.Parameter(
            torch.tensor(_inverse_softplus(anchor_weight))
        )
        self.raw_auxiliary_weight = nn.Parameter(
            torch.tensor(_inverse_softplus(auxiliary_weight))
        )
        self.bias = nn.Parameter(torch.tensor(float(bias)))
        self.raw_temperature = nn.Parameter(
            torch.tensor(_inverse_softplus(temperature))
        )

    @property
    def anchor_weight(self) -> torch.Tensor:
        return F.softplus(self.raw_anchor_weight) + self.minimum_scale

    @property
    def auxiliary_weight(self) -> torch.Tensor:
        return F.softplus(self.raw_auxiliary_weight) + self.minimum_scale

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self.raw_temperature) + self.minimum_scale

    def parameter_values(self) -> dict[str, float]:
        return {
            "anchor_weight": float(self.anchor_weight.detach().cpu()),
            "auxiliary_weight": float(self.auxiliary_weight.detach().cpu()),
            "bias": float(self.bias.detach().cpu()),
            "temperature": float(self.temperature.detach().cpu()),
        }

    def forward(
        self,
        anchor_logits: torch.Tensor,
        auxiliary_logits: torch.Tensor,
    ) -> torch.Tensor:
        if anchor_logits.shape != auxiliary_logits.shape:
            raise ValueError("anchor and auxiliary logits must have equal shapes")
        return (
            self.anchor_weight * anchor_logits.float()
            + self.auxiliary_weight * auxiliary_logits.float()
            + self.bias
        ) / self.temperature
