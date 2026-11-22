from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("positive calibrator initializers must be greater than zero")
    return math.log(math.expm1(value))


class DirectionalEvidenceCalibrator(nn.Module):
    """A bounded, class-shared correction driven by visual/evidence conflict."""

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        beta: float = 1.0,
        tau: float = 0.0,
        temperature: float = 1.0,
        minimum_scale: float = 1.0e-4,
    ) -> None:
        super().__init__()
        if minimum_scale <= 0.0:
            raise ValueError("minimum_scale must be positive")
        self.minimum_scale = float(minimum_scale)
        self.raw_alpha = nn.Parameter(torch.tensor(_inverse_softplus(alpha)))
        self.raw_beta = nn.Parameter(torch.tensor(_inverse_softplus(beta)))
        self.tau = nn.Parameter(torch.tensor(float(tau)))
        self.raw_temperature = nn.Parameter(
            torch.tensor(_inverse_softplus(temperature))
        )

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha) + self.minimum_scale

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta) + self.minimum_scale

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self.raw_temperature) + self.minimum_scale

    def parameter_values(self) -> dict[str, float]:
        return {
            "alpha": float(self.alpha.detach().cpu()),
            "beta": float(self.beta.detach().cpu()),
            "tau": float(self.tau.detach().cpu()),
            "temperature": float(self.temperature.detach().cpu()),
        }

    def forward(
        self,
        visual_logits: torch.Tensor,
        diffusion_evidence: torch.Tensor,
        reliability: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if visual_logits.shape != diffusion_evidence.shape:
            raise ValueError("visual logits and diffusion evidence must have equal shapes")
        if reliability.shape != diffusion_evidence.shape:
            raise ValueError("reliability and diffusion evidence must have equal shapes")

        evidence = torch.tanh(diffusion_evidence.float() / self.beta)
        conflict = visual_logits.float() * evidence
        applicability = torch.sigmoid(
            (self.tau - conflict) / self.temperature
        )
        reliability = reliability.float().clamp(0.0, 1.0)
        correction = self.alpha * reliability * applicability * evidence
        return {
            "logits": visual_logits.float() + correction,
            "correction": correction,
            "applicability": applicability,
            "bounded_evidence": evidence,
            "conflict": conflict,
        }


class SignedUnderActivationCalibrator(nn.Module):
    """A class-shared signed correction with explicit under/over-activation gates."""

    def __init__(
        self,
        *,
        alpha_positive: float = 1.0,
        alpha_negative: float = 1.0,
        beta: float = 1.0,
        positive_threshold: float = 0.0,
        negative_threshold: float = 0.0,
        temperature: float = 1.0,
        minimum_scale: float = 1.0e-4,
    ) -> None:
        super().__init__()
        if minimum_scale <= 0.0:
            raise ValueError("minimum_scale must be positive")
        self.minimum_scale = float(minimum_scale)
        self.raw_alpha_positive = nn.Parameter(
            torch.tensor(_inverse_softplus(alpha_positive))
        )
        self.raw_alpha_negative = nn.Parameter(
            torch.tensor(_inverse_softplus(alpha_negative))
        )
        self.raw_beta = nn.Parameter(torch.tensor(_inverse_softplus(beta)))
        self.positive_threshold = nn.Parameter(
            torch.tensor(float(positive_threshold))
        )
        self.negative_threshold = nn.Parameter(
            torch.tensor(float(negative_threshold))
        )
        self.raw_temperature = nn.Parameter(
            torch.tensor(_inverse_softplus(temperature))
        )

    @property
    def alpha_positive(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_positive) + self.minimum_scale

    @property
    def alpha_negative(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_negative) + self.minimum_scale

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta) + self.minimum_scale

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self.raw_temperature) + self.minimum_scale

    def parameter_values(self) -> dict[str, float]:
        return {
            "alpha_positive": float(self.alpha_positive.detach().cpu()),
            "alpha_negative": float(self.alpha_negative.detach().cpu()),
            "beta": float(self.beta.detach().cpu()),
            "positive_threshold": float(self.positive_threshold.detach().cpu()),
            "negative_threshold": float(self.negative_threshold.detach().cpu()),
            "temperature": float(self.temperature.detach().cpu()),
        }

    def forward(
        self,
        visual_logits: torch.Tensor,
        diffusion_evidence: torch.Tensor,
        reliability: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if visual_logits.shape != diffusion_evidence.shape:
            raise ValueError("visual logits and diffusion evidence must have equal shapes")
        if reliability.shape != diffusion_evidence.shape:
            raise ValueError("reliability and diffusion evidence must have equal shapes")

        visual = visual_logits.float()
        evidence = torch.tanh(diffusion_evidence.float() / self.beta)
        reliability = reliability.float().clamp(0.0, 1.0)
        positive_gate = torch.sigmoid(
            (self.positive_threshold - visual) / self.temperature
        )
        negative_gate = torch.sigmoid(
            (visual - self.negative_threshold) / self.temperature
        )
        positive = self.alpha_positive * positive_gate * evidence.clamp_min(0.0)
        negative = self.alpha_negative * negative_gate * evidence.clamp_max(0.0)
        correction = reliability * (positive + negative)
        return {
            "logits": visual + correction,
            "correction": correction,
            "applicability": torch.where(evidence >= 0.0, positive_gate, negative_gate),
            "bounded_evidence": evidence,
            "conflict": visual * evidence,
        }
