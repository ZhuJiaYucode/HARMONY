from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def reduce_diffusion_trajectory(
    bank: torch.Tensor,
    reliability_evidence_index: int | None = None,
    reliability_temperature: float = 1.0,
    reliability_uncertainty_weight: float = 0.5,
    reliability_group_size: int | None = None,
    decompose_noise_axes: bool = False,
) -> torch.Tensor:
    """Turn [B,C,V,T,K,E] evidence banks into shared timestep tokens.

    View and noise axes are summarized with the same four statistics for every
    class.  No class-specific source or reduction rule is introduced.
    """

    if bank.ndim != 6:
        raise ValueError(f"evidence bank must be [B,C,V,T,K,E], got {tuple(bank.shape)}")
    bank = bank.float()
    axes = bank.permute(0, 1, 3, 5, 2, 4)
    x = axes
    if reliability_evidence_index is None:
        x = x.flatten(-2)
        mean = x.mean(dim=-1)
        std = x.std(dim=-1, unbiased=False)
    else:
        evidence_index = int(reliability_evidence_index)
        if not 0 <= evidence_index < bank.shape[-1]:
            raise ValueError("reliability evidence index is out of range")
        temperature = max(float(reliability_temperature), 1e-6)
        signal = bank[..., evidence_index]
        if reliability_group_size is not None:
            group_size = int(reliability_group_size)
            if group_size <= 0:
                raise ValueError("reliability_group_size must be positive")
            views = int(signal.shape[2])
            if views > 1 and views % group_size:
                raise ValueError(
                    "reliability_group_size must divide the number of views"
                )
        else:
            group_size = 0

        if group_size and signal.shape[2] > 1:
            groups = int(signal.shape[2]) // group_size
            grouped = signal.reshape(
                signal.shape[0],
                signal.shape[1],
                groups,
                group_size,
                signal.shape[3],
                signal.shape[4],
            )
            support = grouped.mean(dim=(-1, -2, -3))
            uncertainty = grouped.std(dim=(-1, -2, -3), unbiased=False)
        else:
            support = signal.mean(dim=(-1, -2))
            uncertainty = signal.std(dim=(-1, -2), unbiased=False)
        quality = support - float(reliability_uncertainty_weight) * uncertainty
        quality = quality - quality.mean(dim=-1, keepdim=True)
        scale = quality.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        reliability_weights = torch.softmax((quality / scale) / temperature, dim=-1)
        if group_size and signal.shape[2] > 1:
            view_weights = reliability_weights.repeat_interleave(group_size, dim=-1)
            view_weights = view_weights / float(group_size)
        else:
            view_weights = reliability_weights
        weights = view_weights[:, :, None, None, :, None]
        weights = weights / float(bank.shape[4])
        mean = (x * weights).sum(dim=(-1, -2))
        variance = ((x - mean[..., None, None]).square() * weights).sum(dim=(-1, -2))
        std = variance.clamp_min(0.0).sqrt()
        x = x.flatten(-2)
    maximum = x.amax(dim=-1)
    minimum = x.amin(dim=-1)
    statistics = [mean, std, maximum, minimum]
    if decompose_noise_axes:
        # Separate semantic/view variability from stochastic matched-noise
        # variability. Both are permutation invariant and class shared.
        view_marginal = axes.mean(dim=-1)
        chain_marginal = axes.mean(dim=-2)
        view_std = view_marginal.std(dim=-1, unbiased=False)
        chain_std = chain_marginal.std(dim=-1, unbiased=False)
        statistics.extend((view_std, chain_std))
    stats = torch.stack(statistics, dim=-1)
    return stats.flatten(-2)


class SemanticHarmonyPosterior(nn.Module):
    """Class-shared posterior over class-conditioned frozen diffusion traces.

    Frozen SD text features condition a shared evidence encoder.  The model has
    no per-class source, alpha, gate, or classifier weights.  The visual branch
    only supplies the legal weak baseline boundary and its class-specific
    feature; the diffusion trajectory produces the residual correction.
    """

    def __init__(
        self,
        evidence_dim: int,
        visual_dim: int,
        text_dim: int,
        hidden_dim: int = 96,
        dropout: float = 0.1,
        underactivation_temperature: float = 1.0,
        max_residual: float = 6.0,
    ) -> None:
        super().__init__()
        self.evidence_dim = int(evidence_dim)
        self.visual_dim = int(visual_dim)
        self.text_dim = int(text_dim)
        self.hidden_dim = int(hidden_dim)
        self.underactivation_temperature = float(underactivation_temperature)
        self.max_residual = float(max_residual)

        self.evidence_encoder = nn.Sequential(
            nn.Linear(self.evidence_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.text_encoder = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.visual_encoder = nn.Sequential(
            nn.Linear(self.visual_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.semantic_scale = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.semantic_shift = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.posterior_encoder = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
        )
        self.diffusion_head = nn.Linear(self.hidden_dim, 1)
        self.reliability_head = nn.Linear(self.hidden_dim, 1)
        self.time_head = nn.Linear(self.hidden_dim, 1)

        self.visual_residual = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.log_residual_scale = nn.Parameter(torch.tensor(0.0))
        self.gate_bias = nn.Parameter(torch.tensor(0.0))

    def _trajectory_states(
        self,
        trajectory: torch.Tensor,
        class_text: torch.Tensor,
    ) -> torch.Tensor:
        if trajectory.ndim != 4:
            raise ValueError(f"trajectory must be [B,C,T,F], got {tuple(trajectory.shape)}")
        if trajectory.shape[-1] != self.evidence_dim:
            raise ValueError(
                f"trajectory feature dim must be {self.evidence_dim}, got {trajectory.shape[-1]}"
            )
        if class_text.ndim != 2 or class_text.shape[0] != trajectory.shape[1]:
            raise ValueError("class_text must be [C,D] and align with trajectory classes")

        previous = torch.cat((trajectory[:, :, :1], trajectory[:, :, :-1]), dim=2)
        delta = trajectory - previous
        evidence = self.evidence_encoder(torch.cat((trajectory, delta), dim=-1))
        semantic = self.text_encoder(F.normalize(class_text.float(), dim=-1))
        scale = torch.tanh(self.semantic_scale(semantic))[None, :, None, :]
        shift = self.semantic_shift(semantic)[None, :, None, :]
        return self.posterior_encoder(evidence * (1.0 + scale) + shift)

    def forward(
        self,
        trajectory: torch.Tensor,
        visual_features: torch.Tensor,
        visual_logits: torch.Tensor,
        class_text: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        states = self._trajectory_states(trajectory, class_text)
        timestep_logits = self.diffusion_head(states).squeeze(-1)
        timestep_reliability = torch.sigmoid(self.reliability_head(states).squeeze(-1))
        time_weights = torch.softmax(
            self.time_head(states).squeeze(-1) + torch.log(timestep_reliability.clamp_min(1e-6)),
            dim=-1,
        )
        diffusion_logits = (time_weights * timestep_logits).sum(dim=-1)
        reliability = (time_weights * timestep_reliability).sum(dim=-1)

        visual_state = self.visual_encoder(visual_features.float())
        diffusion_state = (time_weights[..., None] * states).sum(dim=2)
        unique_residual = self.visual_residual(
            torch.cat((diffusion_state, diffusion_state - visual_state), dim=-1)
        ).squeeze(-1)
        residual = 0.5 * (diffusion_logits + unique_residual)

        temperature = max(self.underactivation_temperature, 1e-4)
        underactivation = torch.sigmoid((-visual_logits.float() + self.gate_bias) / temperature)
        gate = underactivation * reliability
        scale = F.softplus(self.log_residual_scale) + 1e-4
        bounded = self.max_residual * torch.tanh(residual / max(self.max_residual, 1e-4))
        fused_logits = visual_logits.float() + scale * gate * bounded
        return {
            "diffusion_logits": diffusion_logits,
            "timestep_logits": timestep_logits,
            "timestep_reliability": timestep_reliability,
            "time_weights": time_weights,
            "reliability": reliability,
            "residual": bounded,
            "gate": gate,
            "fused_logits": fused_logits,
        }

    @staticmethod
    def harmonic_loss(timestep_logits: torch.Tensor) -> torch.Tensor:
        """Forward-trajectory conditional-mean regression surrogate."""

        if timestep_logits.shape[-1] < 2:
            return timestep_logits.new_tensor(0.0)
        low_noise_teacher = torch.sigmoid(timestep_logits[..., :-1]).detach()
        high_noise_student = torch.sigmoid(timestep_logits[..., 1:])
        return F.mse_loss(high_noise_student, low_noise_teacher)
