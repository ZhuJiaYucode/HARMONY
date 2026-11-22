from __future__ import annotations

import torch
from torch.nn import functional as F


def class_balanced_weights(labels: torch.Tensor, beta: float = 0.999) -> torch.Tensor:
    """Class-balanced weights from effective positive sample counts."""

    counts = labels.float().sum(dim=0).clamp_min(1.0)
    base = torch.full_like(counts, float(beta))
    weights = (1.0 - float(beta)) / (1.0 - torch.pow(base, counts))
    return weights / weights.mean().clamp_min(1e-8)


def multilabel_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_type: str = "bce",
    weight: torch.Tensor | None = None,
    positive_weight: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    gamma_pos: float = 0.0,
    gamma_neg: float = 4.0,
    clip: float = 0.05,
    focal_gamma: float = 2.0,
    db_neg_scale: float = 2.0,
    db_neg_margin: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    """BCE/Focal/ASL/DB loss for multi-label logits."""

    targets = targets.float()
    if valid_mask is None and torch.any(targets < 0):
        valid_mask = targets >= 0
    targets = targets.clamp(0.0, 1.0)
    loss_name = str(loss_type).lower()
    if loss_name in {"bce", "weighted_bce"}:
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    elif loss_name in {"focal", "focal_bce"}:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        prob = torch.sigmoid(logits)
        pt = prob * targets + (1.0 - prob) * (1.0 - targets)
        loss = bce * (1.0 - pt).clamp_min(0.0).pow(float(focal_gamma))
    elif loss_name in {"asl", "asymmetric", "asymmetric_loss"}:
        prob_pos = torch.sigmoid(logits)
        prob_neg = 1.0 - prob_pos
        if clip and clip > 0:
            prob_neg = (prob_neg + float(clip)).clamp(max=1.0)
        log_pos = torch.log(prob_pos.clamp_min(eps))
        log_neg = torch.log(prob_neg.clamp_min(eps))
        loss = -(targets * log_pos + (1.0 - targets) * log_neg)
        gamma = float(gamma_pos) * targets + float(gamma_neg) * (1.0 - targets)
        pt = prob_pos * targets + prob_neg * (1.0 - targets)
        loss = loss * (1.0 - pt).clamp_min(0.0).pow(gamma)
    elif loss_name in {"db", "db_loss", "distribution_balanced", "distribution_balanced_loss"}:
        pos_loss = F.softplus(-logits)
        scale = max(float(db_neg_scale), eps)
        neg_loss = F.softplus(scale * (logits - float(db_neg_margin))) / scale
        loss = targets * pos_loss + (1.0 - targets) * neg_loss
    else:
        raise ValueError(f"Unknown multi-label loss: {loss_type}")

    if positive_weight is not None:
        if positive_weight.ndim == 1:
            positive_weight = positive_weight.view(1, -1)
        positive_scale = 1.0 + targets * (
            positive_weight.to(device=loss.device, dtype=loss.dtype) - 1.0
        )
        loss = loss * positive_scale
    if weight is not None:
        if weight.ndim == 1:
            weight = weight.view(1, -1)
        loss = loss * weight.to(device=loss.device, dtype=loss.dtype)
    if valid_mask is not None:
        mask = valid_mask.to(device=loss.device, dtype=loss.dtype)
        if mask.shape != loss.shape:
            raise ValueError("valid_mask must have the same shape as logits and targets")
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.mean()
