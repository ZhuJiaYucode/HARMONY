from __future__ import annotations

import math

import torch
from torch.nn import functional as F
from torch import nn


class LADMLCHead(nn.Module):
    """Label-agnostic diffusion fusion head for long-tailed MLC.

    The head consumes cached label-wise visual features and cached Stable
    Diffusion U-Net features from several timesteps. Each class learns a query
    over timesteps, then a gate decides how much diffusion semantics to mix into
    the class representation before classification.
    """

    def __init__(
        self,
        num_classes: int = 20,
        feature_dim: int = 256,
        diffusion_dim: int | None = None,
        fusion_dim: int | None = None,
        gate_hidden_dim: int | None = None,
        diffusion_projector_hidden_dim: int = 0,
        residual_scale_init: float = -2.0,
        diffusion_fusion_scale_init: float = -2.0,
        gate_bias_init: float = -2.0,
        use_diffusion_score: bool = False,
        score_scale_init: float = 1.0,
        score_bias_init: float = 0.0,
        score_visual_residual_scale_init: float = -2.0,
        score_fused_residual_scale_init: float = -2.0,
        score_fusion_mode: str = "replace",
        score_residual_scale_init: float = -4.0,
        score_residual_tail_gamma: float = 0.0,
        score_residual_class_indices: list[int] | None = None,
        tail_class_indices: list[int] | None = None,
        tail_score_min_weight: float = 0.0,
        tail_score_weight_init: float = 0.0,
        tail_selective_min_weight: float = 0.0,
        tail_selective_max_weight: float = 1.0,
        tail_selective_bias_init: float = -2.0,
        tail_selective_hidden_dim: int = 0,
        use_evidence_ranker: bool = False,
        evidence_dim: int = 0,
        evidence_hidden_dim: int = 128,
        evidence_dropout: float = 0.0,
        use_evidence_context: bool = False,
        evidence_score_mode: str = "ranker",
        evidence_context_scale_init: float = -2.0,
        evidence_context_tail_gamma: float = 0.0,
        use_logit_mixer: bool = False,
        logit_mixer_init: list[float] | None = None,
        logit_mixer_score_tail_bias: float = 0.0,
        use_raw_score_mixer_branch: bool = False,
        class_prior: list[float] | None = None,
        tail_residual_gamma: float = 0.0,
        timestep_pooling: str = "attention",
        final_logit_source: str = "fused",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.feature_dim = int(feature_dim)
        self.diffusion_dim = int(diffusion_dim or feature_dim)
        self.fusion_dim = int(fusion_dim or feature_dim)
        self.use_diffusion_score = bool(use_diffusion_score)
        self.use_evidence_ranker = bool(use_evidence_ranker)
        self.use_evidence_context = bool(use_evidence_context)
        if self.use_evidence_context and not self.use_evidence_ranker:
            raise ValueError("use_evidence_context=True requires use_evidence_ranker=True")
        self.evidence_score_mode = str(evidence_score_mode).lower()
        if self.evidence_score_mode not in {"ranker", "raw_first"}:
            raise ValueError("evidence_score_mode must be one of: ranker, raw_first")
        self.evidence_dim = int(evidence_dim)
        self.evidence_hidden_dim = int(evidence_hidden_dim)
        self.score_fusion_mode = str(score_fusion_mode).lower()
        if self.score_fusion_mode == "selective_tail":
            self.score_fusion_mode = "tail_selective"
        if self.score_fusion_mode not in {"replace", "residual", "tail_main", "tail_selective"}:
            raise ValueError("score_fusion_mode must be one of: replace, residual, tail_main, tail_selective")
        self.score_residual_tail_gamma = float(score_residual_tail_gamma)
        self.tail_score_min_weight = float(tail_score_min_weight)
        if not 0.0 <= self.tail_score_min_weight < 1.0:
            raise ValueError("tail_score_min_weight must be in [0, 1)")
        self.tail_selective_min_weight = float(tail_selective_min_weight)
        self.tail_selective_max_weight = float(tail_selective_max_weight)
        if not 0.0 <= self.tail_selective_min_weight <= self.tail_selective_max_weight <= 1.0:
            raise ValueError("tail_selective weights must satisfy 0 <= min <= max <= 1")
        self.tail_residual_gamma = float(tail_residual_gamma)
        self.evidence_context_tail_gamma = float(evidence_context_tail_gamma)
        self.use_logit_mixer = bool(use_logit_mixer)
        self.logit_mixer_score_tail_bias = float(logit_mixer_score_tail_bias)
        self.use_raw_score_mixer_branch = bool(use_raw_score_mixer_branch)
        self.timestep_pooling = str(timestep_pooling).lower()
        if self.timestep_pooling not in {"attention", "mean"}:
            raise ValueError("timestep_pooling must be one of: attention, mean")
        self.final_logit_source = str(final_logit_source).lower()
        if self.final_logit_source not in {"fused", "diffusion", "visual"}:
            raise ValueError("final_logit_source must be one of: fused, diffusion, visual")
        gate_hidden_dim = int(gate_hidden_dim or self.fusion_dim)

        self.visual_proj = nn.Linear(self.feature_dim, self.fusion_dim)
        if int(diffusion_projector_hidden_dim) > 0:
            self.diffusion_proj = nn.Sequential(
                nn.Linear(self.diffusion_dim, int(diffusion_projector_hidden_dim)),
                nn.LayerNorm(int(diffusion_projector_hidden_dim)),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(int(diffusion_projector_hidden_dim), self.fusion_dim),
            )
        else:
            self.diffusion_proj = nn.Linear(self.diffusion_dim, self.fusion_dim)
        self.visual_norm = nn.LayerNorm(self.fusion_dim)
        self.diffusion_norm = nn.LayerNorm(self.fusion_dim)
        self.attention_proj = nn.Linear(self.fusion_dim, self.fusion_dim, bias=False)
        self.class_queries = nn.Parameter(
            torch.randn(self.num_classes, self.fusion_dim) / math.sqrt(self.fusion_dim)
        )
        self.diffusion_refine = nn.Sequential(
            nn.Linear(self.fusion_dim * 2, self.fusion_dim),
            nn.LayerNorm(self.fusion_dim),
            nn.SiLU(),
            nn.Linear(self.fusion_dim, self.fusion_dim),
        )
        self.diffusion_out_norm = nn.LayerNorm(self.fusion_dim)
        self.gate = nn.Sequential(
            nn.Linear(self.fusion_dim * 3, gate_hidden_dim),
            nn.SiLU(),
            nn.Linear(gate_hidden_dim, 1),
        )
        nn.init.constant_(self.gate[-1].bias, float(gate_bias_init))
        self.diffusion_fusion_scale = nn.Parameter(torch.tensor(float(diffusion_fusion_scale_init)))
        self.fusion_out_norm = nn.LayerNorm(self.fusion_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.classifier_weight = nn.Parameter(torch.randn(self.num_classes, self.fusion_dim) * 0.02)
        self.classifier_bias = nn.Parameter(torch.zeros(self.num_classes))
        self.visual_residual_scale = nn.Parameter(torch.full((self.num_classes,), float(residual_scale_init)))
        self.diffusion_residual_scale = nn.Parameter(torch.full((self.num_classes,), float(residual_scale_init)))
        self.fused_residual_scale = nn.Parameter(torch.full((self.num_classes,), float(residual_scale_init)))
        self.score_scale = nn.Parameter(torch.full((self.num_classes,), float(score_scale_init)))
        self.score_bias = nn.Parameter(torch.full((self.num_classes,), float(score_bias_init)))
        self.score_visual_residual_scale = nn.Parameter(
            torch.full((self.num_classes,), float(score_visual_residual_scale_init))
        )
        self.score_fused_residual_scale = nn.Parameter(
            torch.full((self.num_classes,), float(score_fused_residual_scale_init))
        )
        self.score_residual_scale = nn.Parameter(
            torch.full((self.num_classes,), float(score_residual_scale_init))
        )
        if class_prior is None:
            prior = torch.ones(self.num_classes, dtype=torch.float32)
        else:
            prior = torch.tensor(class_prior, dtype=torch.float32).flatten()
            if prior.numel() != self.num_classes:
                raise ValueError(f"class_prior must have {self.num_classes} values, got {prior.numel()}")
            prior = prior.clamp_min(1e-8)
            prior = prior / prior.max().clamp_min(1e-8)
        self.register_buffer("class_prior", prior, persistent=True)
        score_residual_mask = torch.ones(self.num_classes, dtype=torch.float32)
        if score_residual_class_indices is not None:
            score_residual_mask.zero_()
            for index in score_residual_class_indices:
                if 0 <= int(index) < self.num_classes:
                    score_residual_mask[int(index)] = 1.0
        self.register_buffer("score_residual_class_mask", score_residual_mask, persistent=True)
        tail_mask = torch.zeros(self.num_classes, dtype=torch.bool)
        for index in tail_class_indices or []:
            if 0 <= int(index) < self.num_classes:
                tail_mask[int(index)] = True
        self.register_buffer("tail_class_mask", tail_mask, persistent=True)
        if self.score_fusion_mode in {"tail_main", "tail_selective"} and not bool(tail_mask.any()):
            raise ValueError(f"score_fusion_mode={self.score_fusion_mode} requires tail_class_indices")
        if self.score_fusion_mode == "tail_main":
            self.tail_score_weight_logit = nn.Parameter(
                torch.full((self.num_classes,), float(tail_score_weight_init))
            )
        else:
            self.tail_score_weight_logit = None
        if self.score_fusion_mode == "tail_selective":
            route_hidden = int(tail_selective_hidden_dim)
            if route_hidden > 0:
                self.tail_score_router = nn.Sequential(
                    nn.Linear(5, route_hidden),
                    nn.SiLU(),
                    nn.Linear(route_hidden, 1),
                )
                nn.init.constant_(self.tail_score_router[-1].bias, float(tail_selective_bias_init))
            else:
                self.tail_score_router = nn.Linear(5, 1)
                nn.init.constant_(self.tail_score_router.bias, float(tail_selective_bias_init))
        else:
            self.tail_score_router = None
        if self.use_logit_mixer:
            mixer_branches = 6 if self.use_raw_score_mixer_branch else 5
            mixer_init = torch.zeros(mixer_branches, dtype=torch.float32)
            if logit_mixer_init is not None:
                mixer_init = torch.tensor(logit_mixer_init, dtype=torch.float32).flatten()
                if mixer_init.numel() != mixer_branches:
                    raise ValueError(f"logit_mixer_init must provide {mixer_branches} branch logits")
            mixer = mixer_init.unsqueeze(0).repeat(self.num_classes, 1)
            if self.logit_mixer_score_tail_bias:
                mixer[:, 4] = mixer[:, 4] + self.logit_mixer_score_tail_bias * (1.0 - prior)
            self.logit_mixer = nn.Parameter(mixer)
        else:
            self.logit_mixer = None

        if self.use_evidence_ranker:
            if self.evidence_dim <= 0:
                raise ValueError("evidence_dim must be positive when use_evidence_ranker=True")
            hidden = self.evidence_hidden_dim
            self.evidence_token_mlp = nn.Sequential(
                nn.Linear(self.evidence_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(float(evidence_dropout)),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
            )
            self.evidence_queries = nn.Parameter(torch.randn(self.num_classes, hidden) / math.sqrt(hidden))
            self.evidence_out_weight = nn.Parameter(torch.randn(self.num_classes, hidden) * 0.02)
            self.evidence_out_bias = nn.Parameter(torch.zeros(self.num_classes))
            if self.use_evidence_context:
                self.evidence_context_proj = nn.Sequential(
                    nn.Linear(hidden, self.fusion_dim),
                    nn.LayerNorm(self.fusion_dim),
                    nn.SiLU(),
                    nn.Dropout(float(evidence_dropout)),
                    nn.Linear(self.fusion_dim, self.fusion_dim),
                )
                self.evidence_context_norm = nn.LayerNorm(self.fusion_dim)
                self.evidence_context_scale = nn.Parameter(
                    torch.full((self.num_classes,), float(evidence_context_scale_init))
                )
            else:
                self.evidence_context_proj = None
        else:
            self.evidence_token_mlp = None
            self.evidence_context_proj = None

    def _classify(self, features: torch.Tensor) -> torch.Tensor:
        return (features * self.classifier_weight.unsqueeze(0)).sum(dim=-1) + self.classifier_bias.unsqueeze(0)

    def _add_baseline_anchor(
        self,
        residual_logits: torch.Tensor,
        baseline_logits: torch.Tensor | None,
        scale_parameter: torch.Tensor,
    ) -> torch.Tensor:
        if baseline_logits is None:
            return residual_logits
        scale = torch.sigmoid(scale_parameter).unsqueeze(0)
        return baseline_logits.float() + scale * residual_logits

    def _score_branch_outputs(self, diffusion_scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if diffusion_scores.ndim == 2:
            if diffusion_scores.shape[1] != self.num_classes:
                raise ValueError(
                    f"diffusion_scores must have {self.num_classes} classes, got {tuple(diffusion_scores.shape)}"
                )
            score_logits = F.softplus(self.score_scale).unsqueeze(0) * diffusion_scores.float()
            return score_logits + self.score_bias.unsqueeze(0), None

        if diffusion_scores.shape[1] != self.num_classes:
            raise ValueError(
                f"diffusion evidence bank must be [B, C, ...], got {tuple(diffusion_scores.shape)}"
            )
        raw_reduced = diffusion_scores.float()
        while raw_reduced.ndim > 3:
            raw_reduced = raw_reduced.mean(dim=2)
        if raw_reduced.shape[-1] != 1:
            raw_reduced = raw_reduced[..., 0]
        else:
            raw_reduced = raw_reduced.squeeze(-1)
        raw_score_logits = F.softplus(self.score_scale).unsqueeze(0) * raw_reduced
        raw_score_logits = raw_score_logits + self.score_bias.unsqueeze(0)
        if not self.use_evidence_ranker:
            return raw_score_logits, None

        if diffusion_scores.shape[-1] != self.evidence_dim:
            raise ValueError(
                f"expected evidence_dim={self.evidence_dim}, got evidence bank shape {tuple(diffusion_scores.shape)}"
            )
        tokens = diffusion_scores.float().reshape(diffusion_scores.shape[0], self.num_classes, -1, self.evidence_dim)
        token_features = self.evidence_token_mlp(tokens)
        attn_logits = torch.einsum("bcth,ch->bct", token_features, self.evidence_queries)
        attn_logits = attn_logits / math.sqrt(float(self.evidence_hidden_dim))
        attn = attn_logits.softmax(dim=-1)
        pooled = torch.einsum("bct,bcth->bch", attn, token_features)
        ranker_logits = (pooled * self.evidence_out_weight.unsqueeze(0)).sum(dim=-1) + self.evidence_out_bias.unsqueeze(0)
        score_logits = raw_score_logits if self.evidence_score_mode == "raw_first" else ranker_logits
        evidence_context = None
        if self.evidence_context_proj is not None:
            evidence_context = self.evidence_context_norm(self.evidence_context_proj(pooled))
        return score_logits, evidence_context

    def _score_branch_logits(self, diffusion_scores: torch.Tensor) -> torch.Tensor:
        return self._score_branch_outputs(diffusion_scores)[0]

    def _residual_scale(self, parameter: torch.Tensor) -> torch.Tensor:
        scale = torch.sigmoid(parameter)
        if self.tail_residual_gamma:
            scale = scale * self.class_prior.to(device=scale.device, dtype=scale.dtype).pow(self.tail_residual_gamma)
        return scale.unsqueeze(0)

    def _score_residual_scale(self) -> torch.Tensor:
        scale = torch.sigmoid(self.score_residual_scale)
        scale = scale * self.score_residual_class_mask.to(device=scale.device, dtype=scale.dtype)
        if self.score_residual_tail_gamma:
            prior = self.class_prior.to(device=scale.device, dtype=scale.dtype).clamp(0.0, 1.0)
            scale = scale * (1.0 - prior).pow(self.score_residual_tail_gamma)
        return scale.unsqueeze(0)

    def _tail_score_weights(self) -> torch.Tensor | None:
        if self.tail_score_weight_logit is None:
            return None
        learned = torch.sigmoid(self.tail_score_weight_logit)
        weights = self.tail_score_min_weight + (1.0 - self.tail_score_min_weight) * learned
        return weights.unsqueeze(0)

    def _tail_selective_route(self, score_logits: torch.Tensor, anchored_logits: torch.Tensor) -> torch.Tensor | None:
        if self.tail_score_router is None:
            return None
        prior = self.class_prior.to(device=score_logits.device, dtype=score_logits.dtype).view(1, -1)
        route_input = torch.stack(
            [
                score_logits.float(),
                anchored_logits.float(),
                (score_logits - anchored_logits).float(),
                torch.sigmoid(score_logits.float()),
                prior.expand_as(score_logits).float(),
            ],
            dim=-1,
        )
        raw_route = torch.sigmoid(self.tail_score_router(route_input).squeeze(-1))
        span = self.tail_selective_max_weight - self.tail_selective_min_weight
        route = self.tail_selective_min_weight + span * raw_route
        return torch.where(self.tail_class_mask.unsqueeze(0), route, torch.zeros_like(route))

    def _evidence_context_scale(self) -> torch.Tensor:
        if not hasattr(self, "evidence_context_scale"):
            return torch.ones((1, self.num_classes), device=self.class_prior.device, dtype=self.class_prior.dtype)
        scale = torch.sigmoid(self.evidence_context_scale)
        if self.evidence_context_tail_gamma:
            prior = self.class_prior.to(device=scale.device, dtype=scale.dtype).clamp(0.0, 1.0)
            scale = scale * (1.0 - prior).pow(self.evidence_context_tail_gamma)
        return scale.unsqueeze(0)

    def _logit_mixer_weights(self) -> torch.Tensor | None:
        if self.logit_mixer is None:
            return None
        return self.logit_mixer.softmax(dim=-1)

    def _raw_score_logits_for_mixer(
        self,
        diffusion_scores: torch.Tensor | None,
        fallback: torch.Tensor,
        raw_score_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if raw_score_logits is not None:
            return raw_score_logits.float()
        if diffusion_scores is None:
            return fallback
        raw = diffusion_scores.float()
        if raw.ndim == 2:
            return raw
        if raw.ndim > 2 and raw.shape[1] == self.num_classes:
            primary_evidence = raw[..., 0]
            return primary_evidence.mean(dim=tuple(range(2, primary_evidence.ndim)))
        return fallback

    def forward(
        self,
        visual_features: torch.Tensor,
        diffusion_features: torch.Tensor,
        baseline_logits: torch.Tensor | None = None,
        diffusion_scores: torch.Tensor | None = None,
        raw_score_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if visual_features.ndim != 3:
            raise ValueError(f"visual_features must be [B, C, D], got {tuple(visual_features.shape)}")
        if diffusion_features.ndim == 2:
            diffusion_features = diffusion_features.unsqueeze(1)
        if diffusion_features.ndim != 3:
            raise ValueError(f"diffusion_features must be [B, K, D], got {tuple(diffusion_features.shape)}")
        if visual_features.shape[1] != self.num_classes:
            raise ValueError(f"expected {self.num_classes} classes, got {visual_features.shape[1]}")
        if visual_features.shape[0] != diffusion_features.shape[0]:
            raise ValueError("visual and diffusion batch sizes must match")

        visual = self.visual_norm(self.visual_proj(visual_features.float()))
        diffusion = self.diffusion_norm(self.diffusion_proj(diffusion_features.float()))
        if self.timestep_pooling == "mean":
            diffusion_context = diffusion.mean(dim=1, keepdim=True).expand(-1, self.num_classes, -1)
            timestep_attention = diffusion.new_full(
                (diffusion.shape[0], self.num_classes, diffusion.shape[1]),
                1.0 / max(diffusion.shape[1], 1),
            )
        else:
            attention_keys = self.attention_proj(diffusion)
            scores = torch.einsum("cd,bkd->bck", self.class_queries, attention_keys) / math.sqrt(self.fusion_dim)
            timestep_attention = scores.softmax(dim=-1)
            diffusion_context = torch.einsum("bck,bkd->bcd", timestep_attention, diffusion)

        queries = self.class_queries.unsqueeze(0).expand(visual.shape[0], -1, -1)
        diffusion_features = self.diffusion_out_norm(
            diffusion_context + self.diffusion_refine(torch.cat([diffusion_context, queries], dim=-1))
        )

        score_logits = None
        evidence_context = None
        if diffusion_scores is not None:
            if diffusion_scores.shape[0] != visual.shape[0]:
                raise ValueError("diffusion_scores and logits batch sizes must match")
            score_logits, evidence_context = self._score_branch_outputs(diffusion_scores)
            if evidence_context is not None:
                context_scale = self._evidence_context_scale().to(
                    device=diffusion_features.device,
                    dtype=diffusion_features.dtype,
                )
                diffusion_features = self.diffusion_out_norm(
                    diffusion_features + context_scale.unsqueeze(-1) * evidence_context
                )

        diffusion_features = self.dropout(diffusion_features)
        visual = self.dropout(visual)
        gate_input = torch.cat([visual, diffusion_features, queries], dim=-1)
        gate = torch.sigmoid(self.gate(gate_input)).squeeze(-1)
        diffusion_scale = torch.sigmoid(self.diffusion_fusion_scale)
        fused = self.fusion_out_norm(visual + diffusion_scale * gate.unsqueeze(-1) * diffusion_features)
        fused_residual_logits = self._classify(fused)
        visual_residual_logits = self._classify(visual)
        diffusion_residual_logits = self._classify(diffusion_features)
        logits = self._add_baseline_anchor(fused_residual_logits, baseline_logits, self.fused_residual_scale)
        visual_logits = self._add_baseline_anchor(visual_residual_logits, baseline_logits, self.visual_residual_scale)
        diffusion_logits = self._add_baseline_anchor(
            diffusion_residual_logits,
            baseline_logits,
            self.diffusion_residual_scale,
        )
        if self.final_logit_source == "diffusion":
            logits = diffusion_logits
        elif self.final_logit_source == "visual":
            logits = visual_logits
        anchored_logits = logits
        score_route = None
        if diffusion_scores is not None:
            if self.use_diffusion_score:
                if self.score_fusion_mode == "residual":
                    logits = anchored_logits + self._score_residual_scale() * score_logits
                elif self.score_fusion_mode == "tail_main":
                    tail_weights = self._tail_score_weights()
                    if tail_weights is None:
                        raise RuntimeError("tail score weights are unavailable")
                    tail_logits = tail_weights * score_logits + (1.0 - tail_weights) * anchored_logits
                    logits = torch.where(self.tail_class_mask.unsqueeze(0), tail_logits, anchored_logits)
                    score_route = torch.where(
                        self.tail_class_mask.unsqueeze(0),
                        tail_weights.expand_as(logits),
                        torch.zeros_like(logits),
                    )
                elif self.score_fusion_mode == "tail_selective":
                    score_route = self._tail_selective_route(score_logits, anchored_logits)
                    if score_route is None:
                        raise RuntimeError("tail selective route is unavailable")
                    tail_logits = score_route * score_logits + (1.0 - score_route) * anchored_logits
                    logits = torch.where(self.tail_class_mask.unsqueeze(0), tail_logits, anchored_logits)
                else:
                    visual_scale = self._residual_scale(self.score_visual_residual_scale)
                    fused_scale = self._residual_scale(self.score_fused_residual_scale)
                    logits = score_logits + visual_scale * visual_residual_logits + fused_scale * fused_residual_logits
                    diffusion_logits = score_logits
        pre_mixer_logits = logits
        mixer_weights = self._logit_mixer_weights()
        if mixer_weights is not None:
            baseline_for_mixer = baseline_logits.float() if baseline_logits is not None else pre_mixer_logits
            score_for_mixer = score_logits if score_logits is not None else pre_mixer_logits
            branch_list = [
                baseline_for_mixer,
                visual_logits,
                diffusion_logits,
                pre_mixer_logits,
                score_for_mixer,
            ]
            if self.use_raw_score_mixer_branch:
                branch_list.append(
                    self._raw_score_logits_for_mixer(
                        diffusion_scores,
                        pre_mixer_logits,
                        raw_score_logits=raw_score_logits,
                    )
                )
            branches = torch.stack(branch_list, dim=-1)
            logits = (branches * mixer_weights.unsqueeze(0)).sum(dim=-1)
        return {
            "logits": logits,
            "visual_logits": visual_logits,
            "diffusion_logits": diffusion_logits,
            "score_logits": score_logits if score_logits is not None else diffusion_logits,
            "anchored_logits": anchored_logits,
            "score_route": score_route,
            "fused_residual_logits": fused_residual_logits,
            "visual_residual_logits": visual_residual_logits,
            "diffusion_residual_logits": diffusion_residual_logits,
            "gate": gate,
            "timestep_attention": timestep_attention,
            "visual_features": visual,
            "diffusion_context": diffusion_context,
            "diffusion_features": diffusion_features,
            "fused_features": fused,
            "visual_residual_scale": torch.sigmoid(self.visual_residual_scale).detach(),
            "diffusion_residual_scale": torch.sigmoid(self.diffusion_residual_scale).detach(),
            "fused_residual_scale": torch.sigmoid(self.fused_residual_scale).detach(),
            "diffusion_fusion_scale": diffusion_scale.detach(),
            "score_visual_residual_scale": torch.sigmoid(self.score_visual_residual_scale).detach(),
            "score_fused_residual_scale": torch.sigmoid(self.score_fused_residual_scale).detach(),
            "score_residual_scale": torch.sigmoid(self.score_residual_scale).detach(),
            "logit_mixer_weights": mixer_weights.detach() if mixer_weights is not None else None,
        }


def tail_gate_regularization(
    gate: torch.Tensor,
    tail_classes: list[int] | torch.Tensor,
    labels: torch.Tensor | None = None,
    non_tail_sparse_weight: float = 0.0,
    negative_sparse_weight: float = 0.0,
) -> torch.Tensor:
    if isinstance(tail_classes, list):
        if not tail_classes:
            return gate.new_tensor(0.0)
        indices = torch.tensor(tail_classes, device=gate.device, dtype=torch.long)
    else:
        indices = tail_classes.to(device=gate.device, dtype=torch.long)
        if indices.numel() == 0:
            return gate.new_tensor(0.0)

    tail_gate = gate.index_select(1, indices)

    if labels is None:
        tail_open = (1.0 - tail_gate).pow(2).mean()
        labels_float = None
    else:
        labels_float = labels.to(device=gate.device).float()
        tail_labels = labels_float.index_select(1, indices)
        positive_mask = tail_labels > 0

        tail_open = gate.new_tensor(0.0)
        if torch.any(positive_mask):
            tail_open = (1.0 - tail_gate[positive_mask]).pow(2).mean()

    regularizer = tail_open

    if float(non_tail_sparse_weight) > 0:
        class_mask = torch.ones(gate.shape[1], device=gate.device, dtype=torch.bool)
        class_mask[indices] = False
        if torch.any(class_mask):
            regularizer = regularizer + float(non_tail_sparse_weight) * gate[:, class_mask].pow(2).mean()

    if float(negative_sparse_weight) > 0 and labels_float is not None:
        negative_mask = labels_float <= 0
        if torch.any(negative_mask):
            regularizer = regularizer + float(negative_sparse_weight) * gate[negative_mask].pow(2).mean()

    return regularizer
