"""Shared order-preserving residual corrector for HARMONY training-only OOF work.

The module has no class-specific parameters.  It starts as the identity mapping
on the learned evidence score and can only add a bounded residual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


FEATURE_NAMES: Tuple[str, ...] = (
    "visual",
    "evidence",
    "reliability",
    "visual_minus_evidence",
    "absolute_disagreement",
    "visual_times_evidence",
)


@dataclass(frozen=True)
class LossConfig:
    pairs_per_class: int = 1024
    preservation_weight: float = 16.0
    preservation_margin_cap: float = 0.25
    residual_l2_weight: float = 0.001


class SharedOrderPreservingResidual(nn.Module):
    """A class-shared MLP that adds a bounded residual to evidence logits."""

    def __init__(self, hidden_dim: int = 16, residual_cap: float = 0.5) -> None:
        super().__init__()
        if hidden_dim <= 0 or residual_cap <= 0:
            raise ValueError("hidden_dim and residual_cap must be positive")
        self.hidden_dim = int(hidden_dim)
        self.residual_cap = float(residual_cap)
        self.network = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES), hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        # Identity initialization is deliberate: optimization must earn every
        # departure from the already strong evidence ranking.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.register_buffer("feature_mean", torch.zeros(len(FEATURE_NAMES)))
        self.register_buffer("feature_std", torch.ones(len(FEATURE_NAMES)))
        self.register_buffer("normalization_fitted", torch.tensor(False))

    @staticmethod
    def raw_features(visual: Tensor, evidence: Tensor, reliability: Tensor) -> Tensor:
        if visual.shape != evidence.shape or visual.shape != reliability.shape:
            raise ValueError("visual, evidence and reliability must share shape")
        return torch.stack(
            (
                visual,
                evidence,
                reliability,
                visual - evidence,
                (visual - evidence).abs(),
                visual * evidence,
            ),
            dim=-1,
        )

    @torch.no_grad()
    def fit_normalization(self, visual: Tensor, evidence: Tensor, reliability: Tensor) -> None:
        features = self.raw_features(visual, evidence, reliability).reshape(-1, len(FEATURE_NAMES))
        mean = features.mean(dim=0)
        std = features.std(dim=0, unbiased=False).clamp_min(1e-6)
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("non-finite normalization statistics")
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std)
        self.normalization_fitted.fill_(True)

    def forward(
        self, visual: Tensor, evidence: Tensor, reliability: Tensor
    ) -> Tuple[Tensor, Tensor]:
        if not bool(self.normalization_fitted.item()):
            raise RuntimeError("fit_normalization must be called from fit rows first")
        features = self.raw_features(visual, evidence, reliability)
        normalized = (features - self.feature_mean) / self.feature_std
        raw_residual = self.network(normalized).squeeze(-1)
        residual = self.residual_cap * torch.tanh(raw_residual)
        return evidence + residual, residual


def sampled_pairwise_preservation_loss(
    corrected: Tensor,
    evidence: Tensor,
    labels: Tensor,
    residual: Tensor,
    generator: torch.Generator,
    config: LossConfig = LossConfig(),
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Balanced classwise pair loss with an evidence-order preservation term.

    For each class, positive/negative pairs are sampled with replacement.  The
    base loss rewards correct ranking.  On pairs already ordered correctly by
    evidence, the preservation term requires the final margin to retain the
    smaller of the evidence margin and a fixed cap.
    """

    if corrected.shape != evidence.shape or corrected.shape != labels.shape:
        raise ValueError("corrected, evidence and labels must share shape")
    if corrected.ndim != 2:
        raise ValueError("inputs must have shape [images, classes]")
    if config.pairs_per_class <= 0:
        raise ValueError("pairs_per_class must be positive")

    rank_terms = []
    preserve_terms = []
    active_counts = []
    for class_index in range(labels.shape[1]):
        positives = torch.where(labels[:, class_index] > 0.5)[0]
        negatives = torch.where(labels[:, class_index] <= 0.5)[0]
        if positives.numel() == 0 or negatives.numel() == 0:
            continue
        positive_choice = positives[
            torch.randint(positives.numel(), (config.pairs_per_class,), generator=generator)
        ]
        negative_choice = negatives[
            torch.randint(negatives.numel(), (config.pairs_per_class,), generator=generator)
        ]
        final_margin = corrected[positive_choice, class_index] - corrected[negative_choice, class_index]
        evidence_margin = evidence[positive_choice, class_index] - evidence[negative_choice, class_index]
        rank_terms.append(F.softplus(-final_margin).mean())
        active = evidence_margin > 0
        active_counts.append(active.float().mean())
        if active.any():
            required = evidence_margin[active].clamp_max(config.preservation_margin_cap)
            preserve_terms.append(F.relu(required - final_margin[active]).mean())
        else:
            preserve_terms.append(final_margin.new_zeros(()))

    if not rank_terms:
        raise ValueError("no class has both positive and negative labels")
    rank_loss = torch.stack(rank_terms).mean()
    preservation_loss = torch.stack(preserve_terms).mean()
    residual_l2 = residual.square().mean()
    total = (
        rank_loss
        + config.preservation_weight * preservation_loss
        + config.residual_l2_weight * residual_l2
    )
    diagnostics = {
        "rank_loss": rank_loss.detach(),
        "preservation_loss": preservation_loss.detach(),
        "residual_l2": residual_l2.detach(),
        "evidence_correct_pair_fraction": torch.stack(active_counts).mean().detach(),
    }
    return total, diagnostics

