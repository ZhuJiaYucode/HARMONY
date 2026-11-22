from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.models.harmony import mean_field_inference


class SpatialSemanticHarmonyPosterior(nn.Module):
    """Shared posterior over scalar and spatial class-conditioned SD traces.

    Every learned mapping is shared across classes. Frozen SD text embeddings
    provide the class identity, while the weak visual classifier contributes
    only its original logit to the under-activation gate and final residual
    boundary.
    """

    def __init__(
        self,
        scalar_dim: int,
        spatial_dim: int,
        text_dim: int,
        num_levels: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        underactivation_temperature: float = 1.0,
        max_residual: float = 6.0,
        reliability_mode: str = "learned",
        consistency_scale: float = 6.0,
        use_energy_prior: bool = False,
        energy_feature_start: int = 8,
        energy_feature_end: int = 16,
        energy_prior_init: float = 1.0,
        use_visual_attention_prior: bool = False,
        visual_prior_init: float = 1.0,
        use_diffusion_contrast_prior: bool = False,
        diffusion_contrast_feature_index: int = 32,
        diffusion_contrast_prior_init: float = 1.0,
        pairwise_enabled: bool = False,
        pair_dim: int = 32,
        mean_field_iterations: int = 3,
        use_confounder_set: bool = False,
        confounder_dim: int = 0,
        source_router_enabled: bool = False,
        scalar_source_dims: list[int] | None = None,
        source_router_temperature: float = 1.0,
        source_router_summary: str = "semantic",
        fusion_mode: str = "underactivation_residual",
        spatial_state_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.scalar_dim = int(scalar_dim)
        self.spatial_dim = int(spatial_dim)
        self.text_dim = int(text_dim)
        self.num_levels = int(num_levels)
        self.hidden_dim = int(hidden_dim)
        self.underactivation_temperature = float(underactivation_temperature)
        self.max_residual = float(max_residual)
        self.reliability_mode = str(reliability_mode).lower()
        if self.reliability_mode not in {"learned", "consistency"}:
            raise ValueError("reliability_mode must be learned or consistency")
        self.consistency_scale = float(consistency_scale)
        self.use_energy_prior = bool(use_energy_prior)
        self.energy_feature_start = int(energy_feature_start)
        self.energy_feature_end = int(energy_feature_end)
        self.use_visual_attention_prior = bool(use_visual_attention_prior)
        self.use_diffusion_contrast_prior = bool(use_diffusion_contrast_prior)
        self.diffusion_contrast_feature_index = int(diffusion_contrast_feature_index)
        self.pairwise_enabled = bool(pairwise_enabled)
        self.pair_dim = int(pair_dim)
        self.mean_field_iterations = int(mean_field_iterations)
        self.use_confounder_set = bool(use_confounder_set)
        self.confounder_dim = int(confounder_dim)
        self.source_router_enabled = bool(source_router_enabled)
        self.scalar_source_dims = [int(value) for value in (scalar_source_dims or [])]
        self.source_router_temperature = float(source_router_temperature)
        self.source_router_summary = str(source_router_summary).lower()
        if self.source_router_summary not in {"semantic", "extrema"}:
            raise ValueError("source_router_summary must be semantic or extrema")
        self.fusion_mode = str(fusion_mode).lower()
        self.spatial_state_enabled = bool(spatial_state_enabled)
        if self.fusion_mode not in {
            "underactivation_residual",
            "shared_linear_diffusion",
        }:
            raise ValueError(
                "fusion_mode must be underactivation_residual or shared_linear_diffusion"
            )
        if self.use_confounder_set and self.confounder_dim <= 0:
            raise ValueError("confounder_dim must be positive when confounder-set inference is enabled")
        if self.use_energy_prior and not (
            0 <= self.energy_feature_start < self.energy_feature_end <= self.spatial_dim
        ):
            raise ValueError("energy feature slice is outside the spatial token dimension")
        if self.use_diffusion_contrast_prior and not (
            0 <= self.diffusion_contrast_feature_index < self.spatial_dim
        ):
            raise ValueError("diffusion contrast feature index is outside the spatial token dimension")

        self.text_encoder = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        if self.source_router_enabled:
            if not self.scalar_source_dims:
                raise ValueError("scalar_source_dims are required when source routing is enabled")
            if sum(self.scalar_source_dims) != self.scalar_dim:
                raise ValueError("scalar_source_dims must sum to scalar_dim")
            if len(set(self.scalar_source_dims)) != 1:
                raise ValueError("shared source routing requires equal scalar source dimensions")
            source_dim = self.scalar_source_dims[0]
            self.scalar_encoder = nn.Sequential(
                nn.Linear(source_dim * 2, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            source_count = len(self.scalar_source_dims) + 1
            self.source_embedding = nn.Parameter(
                torch.zeros(source_count, self.hidden_dim)
            )
            self.source_key = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.source_value = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.source_query = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.source_quality = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, 1),
            )
        else:
            self.scalar_encoder = nn.Sequential(
                nn.Linear(self.scalar_dim * 2, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            self.register_parameter("source_embedding", None)
            self.source_key = None
            self.source_value = None
            self.source_query = None
            self.source_quality = None
        self.scalar_scale = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.scalar_shift = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.spatial_norm = nn.LayerNorm(self.spatial_dim)
        self.spatial_key = nn.Linear(self.spatial_dim, self.hidden_dim, bias=False)
        self.spatial_value = nn.Linear(self.spatial_dim, self.hidden_dim, bias=False)
        self.level_embedding = nn.Parameter(torch.zeros(self.num_levels, self.hidden_dim))
        self.level_quality = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, 1),
        )

        if self.use_confounder_set:
            self.confounder_norm = nn.LayerNorm(self.confounder_dim)
            self.confounder_key = nn.Linear(
                self.confounder_dim,
                self.hidden_dim,
                bias=False,
            )
            self.confounder_value = nn.Linear(
                self.confounder_dim,
                self.hidden_dim,
                bias=False,
            )
            self.confounder_query = nn.Linear(
                self.hidden_dim * 2,
                self.hidden_dim,
                bias=False,
            )
        else:
            self.confounder_norm = None
            self.confounder_key = None
            self.confounder_value = None
            self.confounder_query = None

        self.joint_encoder = nn.Sequential(
            nn.Linear(
                self.hidden_dim * (5 if self.use_confounder_set else 4),
                self.hidden_dim,
            ),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.timestep_head = nn.Linear(self.hidden_dim, 1)
        self.reliability_head = (
            nn.Linear(self.hidden_dim, 1)
            if self.reliability_mode == "learned"
            else None
        )
        self.time_head = nn.Linear(self.hidden_dim, 1)
        self.residual_head = (
            nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, 1),
            )
            if self.fusion_mode == "underactivation_residual"
            else None
        )
        self.log_residual_scale = nn.Parameter(torch.tensor(0.0))
        if self.fusion_mode == "underactivation_residual":
            self.gate_bias = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_parameter("gate_bias", None)
        if self.pairwise_enabled:
            self.pair_projection = nn.Linear(self.hidden_dim, self.pair_dim, bias=False)
            self.pair_kernel = nn.Parameter(torch.eye(self.pair_dim))
            self.edge_semantic_projection = nn.Linear(
                self.hidden_dim,
                self.pair_dim,
                bias=False,
            )
            self.edge_gate_bias = nn.Parameter(torch.tensor(-2.0))
        else:
            self.pair_projection = None
            self.register_parameter("pair_kernel", None)
            self.edge_semantic_projection = None
            self.register_parameter("edge_gate_bias", None)
        if self.use_energy_prior:
            initial = max(float(energy_prior_init), 1e-4)
            self.log_energy_prior = nn.Parameter(
                torch.log(torch.expm1(torch.tensor(initial)))
            )
        else:
            self.register_parameter("log_energy_prior", None)
        if self.use_visual_attention_prior:
            initial = max(float(visual_prior_init), 1e-4)
            self.log_visual_prior = nn.Parameter(
                torch.log(torch.expm1(torch.tensor(initial)))
            )
        else:
            self.register_parameter("log_visual_prior", None)
        if self.use_diffusion_contrast_prior:
            initial = max(float(diffusion_contrast_prior_init), 1e-4)
            self.log_diffusion_contrast_prior = nn.Parameter(
                torch.log(torch.expm1(torch.tensor(initial)))
            )
        else:
            self.register_parameter("log_diffusion_contrast_prior", None)

    def _pairwise_logits(
        self,
        joint_state: torch.Tensor,
        semantic: torch.Tensor,
        candidate_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not self.pairwise_enabled:
            return None
        assert self.pair_projection is not None
        assert self.pair_kernel is not None
        assert self.edge_semantic_projection is not None
        assert self.edge_gate_bias is not None
        classes = joint_state.shape[1]
        if candidate_mask is None:
            raise ValueError(
                "pairwise inference requires a train-derived candidate_mask"
            )
        candidate_mask = torch.as_tensor(
            candidate_mask,
            dtype=torch.bool,
            device=joint_state.device,
        )
        if tuple(candidate_mask.shape) != (classes, classes):
            raise ValueError(
                f"candidate_mask must be [{classes},{classes}], "
                f"got {tuple(candidate_mask.shape)}"
            )
        candidate_mask = candidate_mask | candidate_mask.t()
        candidate_mask.fill_diagonal_(False)
        if not bool(candidate_mask.any()):
            return None

        pair_features = self.pair_projection(joint_state)
        kernel = 0.5 * (self.pair_kernel + self.pair_kernel.t())
        interactions = torch.einsum(
            "bcr,rs,bds->bcd",
            pair_features,
            kernel,
            pair_features,
        )
        interactions = interactions / max(float(self.pair_dim) ** 0.5, 1.0)

        edge_codes = F.normalize(self.edge_semantic_projection(semantic), dim=-1)
        edge_logits = edge_codes @ edge_codes.t()
        edge_logits = (
            edge_logits / max(float(self.pair_dim) ** 0.5, 1.0)
            + self.edge_gate_bias
        )
        edge_gate = torch.sigmoid(edge_logits) * candidate_mask.to(edge_logits.dtype)
        pairwise = torch.tanh(interactions) * edge_gate.unsqueeze(0)
        return 0.5 * (pairwise + pairwise.transpose(1, 2))

    def sparsity_loss(
        self,
        class_text: torch.Tensor,
        candidate_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.pairwise_enabled or candidate_mask is None:
            return self.log_residual_scale.new_tensor(0.0)
        assert self.pair_kernel is not None
        assert self.edge_semantic_projection is not None
        assert self.edge_gate_bias is not None
        mask = torch.as_tensor(
            candidate_mask,
            dtype=torch.bool,
            device=self.pair_kernel.device,
        )
        if not bool(mask.any()):
            return self.pair_kernel.new_tensor(0.0)
        semantic = self.text_encoder(F.normalize(class_text.float(), dim=-1))
        edge_codes = F.normalize(self.edge_semantic_projection(semantic), dim=-1)
        edge_logits = edge_codes @ edge_codes.t()
        edge_logits = (
            edge_logits / max(float(self.pair_dim) ** 0.5, 1.0)
            + self.edge_gate_bias
        )
        gates = torch.sigmoid(edge_logits)
        return gates[mask].mean()

    def _scalar_states(self, trajectory: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        previous = torch.cat((trajectory[:, :, :1], trajectory[:, :, :-1]), dim=2)
        encoded = self.scalar_encoder(torch.cat((trajectory, trajectory - previous), dim=-1))
        scale = torch.tanh(self.scalar_scale(semantic))[None, :, None, :]
        shift = self.scalar_shift(semantic)[None, :, None, :]
        return encoded * (1.0 + scale) + shift

    def _scalar_source_states(
        self,
        trajectory: torch.Tensor,
        semantic: torch.Tensor,
    ) -> torch.Tensor:
        chunks = trajectory.split(self.scalar_source_dims, dim=-1)
        states = [self._scalar_states(chunk, semantic) for chunk in chunks]
        return torch.stack(states, dim=3)

    def _route_sources(
        self,
        scalar_sources: torch.Tensor,
        spatial_state: torch.Tensor,
        semantic: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Marginalize global/local/spatial trajectories with one shared router."""

        if not self.source_router_enabled:
            raise RuntimeError("source routing is disabled")
        assert self.source_embedding is not None
        assert self.source_key is not None
        assert self.source_value is not None
        assert self.source_query is not None
        assert self.source_quality is not None
        sources = torch.cat((scalar_sources, spatial_state.unsqueeze(3)), dim=3)
        typed = sources + self.source_embedding[None, None, None, :, :]
        keys = self.source_key(typed)
        values = self.source_value(typed)
        query = self.source_query(semantic)[None, :, None, None, :]
        logits = (keys * query).sum(dim=-1) / max(float(self.hidden_dim) ** 0.5, 1.0)
        logits = logits + self.source_quality(typed).squeeze(-1)
        temperature = max(self.source_router_temperature, 1e-4)
        weights = torch.softmax(logits / temperature, dim=3)
        mean = (weights[..., None] * values).sum(dim=3)
        variance = (
            weights[..., None] * (values - mean.unsqueeze(3)).square()
        ).sum(dim=3)
        return mean, variance.sqrt(), values.amax(dim=3), values.amin(dim=3), weights

    def _spatial_states(
        self,
        tokens: torch.Tensor,
        semantic: torch.Tensor,
        visual_attention: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if tokens.ndim != 6:
            raise ValueError(
                "spatial tokens must be [B,C,T,L,P,D], "
                f"got {tuple(tokens.shape)}"
            )
        if tokens.shape[3] != self.num_levels or tokens.shape[-1] != self.spatial_dim:
            raise ValueError(
                f"expected L={self.num_levels}, D={self.spatial_dim}; got {tuple(tokens.shape)}"
            )
        x = self.spatial_norm(tokens.float())
        keys = self.spatial_key(x) + self.level_embedding[None, None, None, :, None, :]
        values = self.spatial_value(x) + self.level_embedding[None, None, None, :, None, :]
        query = F.normalize(semantic, dim=-1)
        attention_logits = torch.einsum("bctlph,ch->bctlp", keys, query)
        attention_logits = attention_logits / max(float(self.hidden_dim) ** 0.5, 1.0)
        if self.use_energy_prior:
            energy = tokens[..., self.energy_feature_start : self.energy_feature_end].float().mean(dim=-1)
            energy = energy - energy.mean(dim=-1, keepdim=True)
            energy = energy / energy.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
            assert self.log_energy_prior is not None
            attention_logits = attention_logits + F.softplus(self.log_energy_prior) * energy
        if self.use_diffusion_contrast_prior:
            contrast = tokens[..., self.diffusion_contrast_feature_index].float()
            contrast = contrast - contrast.mean(dim=-1, keepdim=True)
            contrast = contrast / contrast.std(
                dim=-1,
                keepdim=True,
                unbiased=False,
            ).clamp_min(1e-5)
            assert self.log_diffusion_contrast_prior is not None
            attention_logits = (
                attention_logits
                + F.softplus(self.log_diffusion_contrast_prior) * contrast
            )
        if self.use_visual_attention_prior:
            if visual_attention is None:
                raise ValueError("visual attention prior is enabled but no attention tensor was provided")
            expected = (tokens.shape[0], tokens.shape[1], tokens.shape[4])
            if tuple(visual_attention.shape) != expected:
                raise ValueError(
                    f"visual attention must be {expected}, got {tuple(visual_attention.shape)}"
                )
            prior = torch.log(visual_attention.float().clamp_min(1e-8))
            prior = prior - prior.mean(dim=-1, keepdim=True)
            prior = prior / prior.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
            assert self.log_visual_prior is not None
            attention_logits = attention_logits + F.softplus(self.log_visual_prior) * prior[:, :, None, None, :]
        spatial_attention = attention_logits.softmax(dim=-1)
        level_states = torch.einsum("bctlp,bctlph->bctlh", spatial_attention, values)
        level_logits = self.level_quality(level_states).squeeze(-1)
        level_weights = level_logits.softmax(dim=-1)
        states = (level_weights[..., None] * level_states).sum(dim=3)
        return states, spatial_attention, level_weights

    def _confounder_states(
        self,
        tokens: torch.Tensor,
        scalar_states: torch.Tensor,
        spatial_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_confounder_set:
            raise RuntimeError("confounder-set inference is disabled")
        if tokens.ndim != 6:
            raise ValueError(
                "confounder tokens must be [B,C,T,V,K,E], "
                f"got {tuple(tokens.shape)}"
            )
        if tokens.shape[:3] != scalar_states.shape[:3]:
            raise ValueError("confounder tokens must align with scalar states on B,C,T")
        if tokens.shape[-1] != self.confounder_dim:
            raise ValueError(
                f"expected confounder dim {self.confounder_dim}, got {tokens.shape[-1]}"
            )
        assert self.confounder_norm is not None
        assert self.confounder_key is not None
        assert self.confounder_value is not None
        assert self.confounder_query is not None
        views = self.confounder_norm(tokens.float()).flatten(3, 4)
        keys = self.confounder_key(views)
        values = self.confounder_value(views)
        query = self.confounder_query(
            torch.cat((scalar_states, spatial_states), dim=-1)
        )
        attention_logits = torch.einsum("bcth,bctvh->bctv", query, keys)
        attention_logits = attention_logits / max(float(self.hidden_dim) ** 0.5, 1.0)
        weights = attention_logits.softmax(dim=-1)
        state = torch.einsum("bctv,bctvh->bcth", weights, values)
        return state, weights

    def forward(
        self,
        scalar_trajectory: torch.Tensor,
        spatial_tokens: torch.Tensor,
        visual_logits: torch.Tensor,
        class_text: torch.Tensor,
        visual_attention: torch.Tensor | None = None,
        candidate_mask: torch.Tensor | None = None,
        confounder_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if scalar_trajectory.ndim != 4:
            raise ValueError(
                "scalar trajectory must be [B,C,T,F], "
                f"got {tuple(scalar_trajectory.shape)}"
            )
        if scalar_trajectory.shape[-1] != self.scalar_dim:
            raise ValueError(f"expected scalar dim {self.scalar_dim}")
        if spatial_tokens.shape[:3] != scalar_trajectory.shape[:3]:
            raise ValueError("scalar and spatial trajectories must align on B,C,T")
        if class_text.ndim != 2 or class_text.shape[0] != scalar_trajectory.shape[1]:
            raise ValueError("class_text must be [C,D] and align with trajectory classes")

        semantic = self.text_encoder(F.normalize(class_text.float(), dim=-1))
        if self.spatial_state_enabled:
            spatial_states, spatial_attention, level_weights = self._spatial_states(
                spatial_tokens,
                semantic,
                visual_attention=visual_attention,
            )
        else:
            batch, classes, timesteps, levels, positions = spatial_tokens.shape[:5]
            spatial_states = spatial_tokens.new_zeros(
                batch,
                classes,
                timesteps,
                self.hidden_dim,
                dtype=torch.float32,
            )
            spatial_attention = spatial_tokens.new_zeros(
                batch,
                classes,
                timesteps,
                levels,
                positions,
                dtype=torch.float32,
            )
            level_weights = spatial_tokens.new_zeros(
                batch,
                classes,
                timesteps,
                levels,
                dtype=torch.float32,
            )
        source_weights = None
        if self.source_router_enabled:
            scalar_sources = self._scalar_source_states(
                scalar_trajectory.float(), semantic
            )
            scalar_states = scalar_sources.mean(dim=3)
            routed, disagreement, maximum, minimum, source_weights = self._route_sources(
                scalar_sources,
                spatial_states,
                semantic,
            )
            if self.source_router_summary == "extrema":
                joint_parts = [routed, disagreement, maximum, minimum]
            else:
                semantic_state = semantic[None, :, None, :].expand_as(routed)
                joint_parts = [
                    routed,
                    disagreement,
                    routed * semantic_state,
                    routed - semantic_state,
                ]
        else:
            scalar_states = self._scalar_states(scalar_trajectory.float(), semantic)
            joint_parts = [
                scalar_states,
                spatial_states,
                scalar_states - spatial_states,
                scalar_states * spatial_states,
            ]
        confounder_weights = None
        if self.use_confounder_set:
            if confounder_tokens is None:
                raise ValueError("confounder-set inference requires confounder tokens")
            confounder_state, confounder_weights = self._confounder_states(
                confounder_tokens,
                scalar_states,
                spatial_states,
            )
            joint_parts.append(confounder_state)
        joint = self.joint_encoder(torch.cat(joint_parts, dim=-1))
        timestep_logits = self.timestep_head(joint).squeeze(-1)
        if self.reliability_mode == "consistency":
            center = timestep_logits.mean(dim=-1, keepdim=True)
            deviation = (timestep_logits - center).abs()
            timestep_reliability = torch.exp(-self.consistency_scale * deviation)
        else:
            assert self.reliability_head is not None
            timestep_reliability = torch.sigmoid(self.reliability_head(joint).squeeze(-1))
        time_weights = torch.softmax(
            self.time_head(joint).squeeze(-1)
            + torch.log(timestep_reliability.clamp_min(1e-6)),
            dim=-1,
        )
        diffusion_unary = (time_weights * timestep_logits).sum(dim=-1)
        reliability = (time_weights * timestep_reliability).sum(dim=-1)
        joint_state = (time_weights[..., None] * joint).sum(dim=2)
        pairwise = self._pairwise_logits(joint_state, semantic, candidate_mask)
        diffusion_logits, diffusion_probabilities = mean_field_inference(
            diffusion_unary,
            pairwise,
            iterations=self.mean_field_iterations,
        )
        if self.fusion_mode == "shared_linear_diffusion":
            residual = diffusion_logits
            gate = torch.ones_like(diffusion_logits)
        else:
            assert self.residual_head is not None
            assert self.gate_bias is not None
            learned_residual = self.residual_head(joint_state).squeeze(-1)
            residual = 0.5 * (diffusion_logits + learned_residual)
            temperature = max(self.underactivation_temperature, 1e-4)
            underactivation = torch.sigmoid(
                (-visual_logits.float() + self.gate_bias) / temperature
            )
            gate = underactivation * reliability
        scale = F.softplus(self.log_residual_scale) + 1e-4
        bounded = self.max_residual * torch.tanh(
            residual / max(self.max_residual, 1e-4)
        )
        fused_logits = visual_logits.float() + scale * gate * bounded
        return {
            "diffusion_logits": diffusion_logits,
            "diffusion_probabilities": diffusion_probabilities,
            "diffusion_unary": diffusion_unary,
            "pairwise": pairwise,
            "timestep_logits": timestep_logits,
            "timestep_reliability": timestep_reliability,
            "time_weights": time_weights,
            "spatial_attention": spatial_attention,
            "level_weights": level_weights,
            "confounder_weights": confounder_weights,
            "source_weights": source_weights,
            "reliability": reliability,
            "residual": bounded,
            "gate": gate,
            "fused_logits": fused_logits,
        }

    @staticmethod
    def harmonic_loss(timestep_logits: torch.Tensor) -> torch.Tensor:
        if timestep_logits.shape[-1] < 2:
            return timestep_logits.new_tensor(0.0)
        teacher = torch.sigmoid(timestep_logits[..., :-1]).detach()
        student = torch.sigmoid(timestep_logits[..., 1:])
        return F.mse_loss(student, teacher)

    @staticmethod
    def ranking_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Class-balanced pairwise AP surrogate within each mini-batch."""

        losses = []
        labels = labels.bool()
        for class_index in range(logits.shape[1]):
            positive = logits[labels[:, class_index], class_index]
            negative = logits[~labels[:, class_index], class_index]
            if positive.numel() and negative.numel():
                margin = positive[:, None] - negative[None, :]
                losses.append(F.softplus(-margin).mean())
        if not losses:
            return logits.new_tensor(0.0)
        return torch.stack(losses).mean()
