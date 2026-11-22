from __future__ import annotations

import torch
from torch import nn


class BoundedDisagreementCalibrator(nn.Module):
    """Move a visual logit toward calibrated evidence with a bounded residual.

    All three scalar parameters are shared across samples and categories.  The
    correction direction is determined by the disagreement between the visual
    anchor and the calibrated evidence target, rather than by the absolute sign
    of the evidence logit.
    """

    def __init__(
        self,
        *,
        alpha: float = 64.0,
        blend: float = 0.5,
        evidence_scale: float = 2.0,
    ) -> None:
        super().__init__()
        if alpha <= 0.0:
            raise ValueError("alpha must be positive")
        if not 0.0 <= blend <= 1.0:
            raise ValueError("blend must lie in [0, 1]")
        if evidence_scale <= 0.0:
            raise ValueError("evidence_scale must be positive")
        self.register_buffer("alpha", torch.tensor(float(alpha)))
        self.register_buffer("blend", torch.tensor(float(blend)))
        self.register_buffer("evidence_scale", torch.tensor(float(evidence_scale)))

    def parameter_values(self) -> dict[str, float]:
        return {
            "alpha": float(self.alpha.detach().cpu()),
            "blend": float(self.blend.detach().cpu()),
            "evidence_scale": float(self.evidence_scale.detach().cpu()),
        }

    def forward(
        self,
        visual_logits: torch.Tensor,
        diffusion_evidence: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if visual_logits.shape != diffusion_evidence.shape:
            raise ValueError("visual logits and diffusion evidence must have equal shapes")
        visual = visual_logits.float()
        evidence_target = self.evidence_scale * diffusion_evidence.float()
        disagreement = self.blend * (evidence_target - visual)
        correction = self.alpha * torch.tanh(disagreement / self.alpha)
        return {
            "logits": visual + correction,
            "correction": correction,
            "evidence_target": evidence_target,
            "disagreement": disagreement,
        }
