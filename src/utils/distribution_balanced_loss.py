from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DistributionBalancedLoss(nn.Module):
    """Distribution-Balanced Loss for long-tailed multi-label learning.

    This is a framework-independent implementation of the formulation from
    Wu et al., "Distribution-Balanced Loss for Multi-Label Classification in
    Long-Tailed Datasets" (ECCV 2020). It combines co-occurrence-aware
    rebalanced weights, class-prior logit initialization, negative-tolerant
    regularization, and focal modulation.
    """

    def __init__(
        self,
        class_frequency: torch.Tensor | list[float],
        train_size: int,
        *,
        map_alpha: float = 0.1,
        map_beta: float = 10.0,
        map_gamma: float = 0.2,
        init_bias: float = 0.05,
        negative_scale: float = 2.0,
        focal_gamma: float = 2.0,
        focal_balance: float = 2.0,
        reduction: str = "mean",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        frequency = torch.as_tensor(class_frequency, dtype=torch.float32).flatten()
        if frequency.numel() == 0:
            raise ValueError("class_frequency must contain at least one class")
        if int(train_size) <= 0:
            raise ValueError("train_size must be positive")
        if torch.any(frequency <= 0):
            raise ValueError("official DB-Loss requires positive frequency for every class")
        if torch.any(frequency >= float(train_size)):
            raise ValueError("class frequencies must be smaller than train_size")
        if float(negative_scale) <= 0:
            raise ValueError("negative_scale must be positive")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"unsupported reduction: {reduction}")

        self.map_alpha = float(map_alpha)
        self.map_beta = float(map_beta)
        self.map_gamma = float(map_gamma)
        self.negative_scale = float(negative_scale)
        self.focal_gamma = float(focal_gamma)
        self.focal_balance = float(focal_balance)
        self.reduction = reduction
        self.eps = float(eps)

        frequency_inverse = frequency.reciprocal()
        prior_bias = -torch.log(float(train_size) / frequency - 1.0)
        prior_bias = prior_bias * float(init_bias) / self.negative_scale
        self.register_buffer("class_frequency", frequency)
        self.register_buffer("frequency_inverse", frequency_inverse)
        self.register_buffer("prior_bias", prior_bias)

    def rebalance_weight(self, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        frequency_inverse = self.frequency_inverse.to(device=targets.device, dtype=targets.dtype)
        repeat_rate = (targets * frequency_inverse.unsqueeze(0)).sum(dim=1, keepdim=True)
        repeat_rate = repeat_rate.clamp_min(self.eps)
        positive_repeat_rate = frequency_inverse.unsqueeze(0) / repeat_rate
        return torch.sigmoid(
            self.map_beta * (positive_repeat_rate - self.map_gamma)
        ) + self.map_alpha

    def regularize_logits(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        targets = targets.to(device=logits.device, dtype=logits.dtype)
        bias = self.prior_bias.to(device=logits.device, dtype=logits.dtype)
        biased_logits = logits + bias.unsqueeze(0)
        negative_mask = 1.0 - targets
        regularized_logits = biased_logits * targets + biased_logits * negative_mask * self.negative_scale
        regularized_weights = weights * targets + weights * negative_mask / self.negative_scale
        return regularized_logits, regularized_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(
                f"logits and targets must have identical shape, got {tuple(logits.shape)} "
                f"and {tuple(targets.shape)}"
            )
        if logits.shape[-1] != self.class_frequency.numel():
            raise ValueError(
                f"expected {self.class_frequency.numel()} classes, got {logits.shape[-1]}"
            )

        targets = targets.to(device=logits.device, dtype=logits.dtype)
        weights = self.rebalance_weight(targets).to(dtype=logits.dtype)
        regularized_logits, weights = self.regularize_logits(logits, targets, weights)

        bce = F.binary_cross_entropy_with_logits(
            regularized_logits,
            targets,
            reduction="none",
        )
        probability_correct = torch.exp(-bce)
        loss = (
            self.focal_balance
            * (1.0 - probability_correct).clamp_min(0.0).pow(self.focal_gamma)
            * bce
            * weights
        )
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean":
            return loss.mean()
        return loss
