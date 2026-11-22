from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def build_sparse_candidate_mask(
    labels: torch.Tensor,
    top_k: int,
    min_cooccurrence: int = 2,
) -> torch.Tensor:
    """Build a symmetric train-only candidate graph from label co-occurrence."""

    labels = labels.float()
    if labels.ndim != 2:
        raise ValueError(f"labels must be [N, C], got {tuple(labels.shape)}")
    num_classes = labels.shape[1]
    if top_k <= 0 or num_classes <= 1:
        return torch.zeros(num_classes, num_classes, dtype=torch.bool)

    counts = labels.sum(dim=0)
    cooccurrence = labels.t() @ labels
    denom = torch.sqrt(counts[:, None] * counts[None, :]).clamp_min(1.0)
    scores = cooccurrence / denom
    scores[cooccurrence < int(min_cooccurrence)] = -float("inf")
    scores.fill_diagonal_(-float("inf"))

    k = min(int(top_k), num_classes - 1)
    neighbors = scores.topk(k=k, dim=1).indices
    directed = torch.zeros_like(scores, dtype=torch.bool)
    directed.scatter_(1, neighbors, True)
    directed &= torch.isfinite(scores)
    mask = directed | directed.t()
    mask.fill_diagonal_(False)
    return mask


def mean_field_inference(
    unary_logits: torch.Tensor,
    pairwise_logits: torch.Tensor | None,
    iterations: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the same bounded mean-field update used for training and inference."""

    if unary_logits.ndim != 2:
        raise ValueError(f"unary_logits must be [B, C], got {tuple(unary_logits.shape)}")
    field = unary_logits
    probabilities = torch.sigmoid(field)
    if pairwise_logits is None:
        return field, probabilities
    expected_shape = (unary_logits.shape[0], unary_logits.shape[1], unary_logits.shape[1])
    if tuple(pairwise_logits.shape) != expected_shape:
        raise ValueError(f"pairwise_logits must be {expected_shape}, got {tuple(pairwise_logits.shape)}")
    for _ in range(max(0, int(iterations))):
        field = unary_logits + torch.einsum("bcd,bd->bc", pairwise_logits, probabilities)
        probabilities = torch.sigmoid(field)
    return field, probabilities


class HarmonyCore(nn.Module):
    """Low-rank structured posterior over cached frozen-diffusion tokens.

    Inputs contain fixed-grid tokens from multiple frozen U-Net levels. Spatial
    attention is normalized inside each level so a high-resolution level cannot
    dominate merely because it contains more tokens.
    """

    def __init__(
        self,
        num_classes: int,
        token_dim: int,
        num_levels: int,
        rank: int = 32,
        query_dim: int = 64,
        pair_dim: int = 32,
        mean_field_iterations: int = 3,
        low_rank_shared: bool = True,
        pairwise_enabled: bool = False,
        candidate_mask: torch.Tensor | None = None,
        dropout: float = 0.0,
        max_timestep: int = 1000,
        class_semantics: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.token_dim = int(token_dim)
        self.num_levels = int(num_levels)
        self.rank = int(rank)
        self.query_dim = int(query_dim)
        self.pair_dim = int(pair_dim)
        self.mean_field_iterations = int(mean_field_iterations)
        self.low_rank_shared = bool(low_rank_shared)
        self.pairwise_enabled = bool(pairwise_enabled)
        self.max_timestep = max(1, int(max_timestep))
        self.semantic_conditioned = class_semantics is not None
        if class_semantics is not None:
            class_semantics = torch.as_tensor(class_semantics, dtype=torch.float32)
            if class_semantics.ndim != 2 or class_semantics.shape[0] != self.num_classes:
                raise ValueError(
                    f"class_semantics must be [{self.num_classes}, D], "
                    f"got {tuple(class_semantics.shape)}"
                )
            self.register_buffer(
                "class_semantics",
                F.normalize(class_semantics, dim=-1),
                persistent=True,
            )
            self.semantic_adapter = nn.Sequential(
                nn.Linear(int(class_semantics.shape[1]), self.rank, bias=False),
                nn.LayerNorm(self.rank),
                nn.SiLU(),
                nn.Linear(self.rank, self.rank, bias=False),
            )
        else:
            self.register_buffer("class_semantics", None, persistent=True)
            self.semantic_adapter = None

        self.token_norm = nn.LayerNorm(self.token_dim)
        self.key_projection = nn.Linear(self.token_dim, self.query_dim, bias=False)
        self.value_projection = nn.Linear(self.token_dim, self.rank, bias=False)
        self.level_key_embedding = nn.Parameter(torch.zeros(self.num_levels, self.query_dim))
        self.level_value_embedding = nn.Parameter(torch.zeros(self.num_levels, self.rank))
        self.time_projection = nn.Sequential(
            nn.Linear(self.rank, self.rank),
            nn.SiLU(),
            nn.Linear(self.rank, self.rank),
        )
        self.dropout = nn.Dropout(float(dropout))

        if self.low_rank_shared:
            self.class_codes = (
                None
                if self.semantic_conditioned
                else nn.Parameter(
                    torch.randn(self.num_classes, self.rank) / math.sqrt(float(self.rank))
                )
            )
            self.query_projection = nn.Linear(self.rank, self.query_dim, bias=False)
            self.level_selector = nn.Linear(self.rank, self.num_levels, bias=False)
            self.class_queries = None
            self.unary_weight = None
            self.level_logits = None
        else:
            self.class_codes = None
            self.query_projection = None
            self.level_selector = None
            self.class_queries = nn.Parameter(
                torch.randn(self.num_classes, self.query_dim) / math.sqrt(float(self.query_dim))
            )
            self.unary_weight = nn.Parameter(
                torch.randn(self.num_classes, self.rank) / math.sqrt(float(self.rank))
            )
            self.level_logits = nn.Parameter(torch.zeros(self.num_classes, self.num_levels))
        if self.semantic_conditioned:
            self.unary_bias = None
            self.unary_bias_head = nn.Linear(self.rank, 1)
        else:
            self.unary_bias = nn.Parameter(torch.zeros(self.num_classes))
            self.unary_bias_head = None

        if candidate_mask is None:
            candidate_mask = torch.ones(self.num_classes, self.num_classes, dtype=torch.bool)
            candidate_mask.fill_diagonal_(False)
        candidate_mask = torch.as_tensor(candidate_mask, dtype=torch.bool)
        if tuple(candidate_mask.shape) != (self.num_classes, self.num_classes):
            raise ValueError(
                f"candidate_mask must be [{self.num_classes}, {self.num_classes}], "
                f"got {tuple(candidate_mask.shape)}"
            )
        candidate_mask = candidate_mask | candidate_mask.t()
        candidate_mask.fill_diagonal_(False)
        self.register_buffer("candidate_mask", candidate_mask, persistent=True)

        self.pair_projection = nn.Linear(self.rank, self.pair_dim, bias=False)
        self.pair_kernel = nn.Parameter(torch.eye(self.pair_dim))
        if self.semantic_conditioned:
            self.edge_gate_logits = None
            self.edge_gate_projection = nn.Linear(self.rank, self.pair_dim, bias=False)
            self.edge_gate_bias = nn.Parameter(torch.tensor(-2.0))
        else:
            self.edge_gate_logits = nn.Parameter(
                torch.full((self.num_classes, self.num_classes), -2.0)
            )
            self.edge_gate_projection = None
            self.register_parameter("edge_gate_bias", None)

    def _time_embedding(self, timesteps: torch.Tensor, dim: int) -> torch.Tensor:
        timesteps = timesteps.float().flatten() / float(self.max_timestep)
        half = dim // 2
        if half == 0:
            return timesteps[:, None]
        frequencies = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, device=timesteps.device, dtype=timesteps.dtype)
            / max(half - 1, 1)
        )
        angles = timesteps[:, None] * frequencies[None, :] * float(self.max_timestep)
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if embedding.shape[1] < dim:
            embedding = torch.cat([embedding, embedding.new_zeros(embedding.shape[0], 1)], dim=1)
        return embedding[:, :dim]

    def _class_parameters(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.low_rank_shared:
            assert self.query_projection is not None
            assert self.level_selector is not None
            if self.semantic_conditioned:
                assert self.class_semantics is not None
                assert self.semantic_adapter is not None
                class_codes = F.normalize(
                    self.semantic_adapter(self.class_semantics),
                    dim=-1,
                )
            else:
                assert self.class_codes is not None
                class_codes = self.class_codes
            queries = self.query_projection(class_codes)
            unary_weight = class_codes
            level_logits = self.level_selector(class_codes)
            return queries, unary_weight, level_logits
        assert self.class_queries is not None
        assert self.unary_weight is not None
        assert self.level_logits is not None
        return self.class_queries, self.unary_weight, self.level_logits

    def encode_classes(
        self,
        tokens: torch.Tensor,
        timesteps: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if tokens.ndim != 4:
            raise ValueError(f"tokens must be [B, L, P, D], got {tuple(tokens.shape)}")
        batch, levels, _, token_dim = tokens.shape
        if levels != self.num_levels or token_dim != self.token_dim:
            raise ValueError(
                f"expected tokens [B, {self.num_levels}, P, {self.token_dim}], got {tuple(tokens.shape)}"
            )
        if timesteps.numel() != batch:
            raise ValueError(f"timesteps must contain {batch} entries, got {timesteps.numel()}")

        x = self.token_norm(tokens.float())
        keys = self.key_projection(x) + self.level_key_embedding[None, :, None, :]
        values = self.value_projection(x) + self.level_value_embedding[None, :, None, :]
        time_value = self.time_projection(self._time_embedding(timesteps, self.rank))
        values = values + time_value[:, None, None, :]

        queries, _, level_logits = self._class_parameters()
        attention_logits = torch.einsum("blpq,cq->bclp", keys, queries)
        attention_logits = attention_logits / math.sqrt(float(self.query_dim))
        attention = attention_logits.softmax(dim=-1)
        level_features = torch.einsum("bclp,blpr->bclr", attention, values)
        level_weights = level_logits.softmax(dim=-1)
        class_features = torch.einsum("cl,bclr->bcr", level_weights, level_features)
        class_features = self.dropout(class_features)
        return class_features, attention if return_attention else None

    def _pairwise_logits(self, class_features: torch.Tensor) -> torch.Tensor | None:
        if not self.pairwise_enabled or not bool(self.candidate_mask.any()):
            return None
        pair_features = self.pair_projection(class_features)
        kernel = 0.5 * (self.pair_kernel + self.pair_kernel.t())
        interactions = torch.einsum("bcr,rs,bds->bcd", pair_features, kernel, pair_features)
        interactions = interactions / math.sqrt(float(self.pair_dim))

        if self.semantic_conditioned:
            assert self.edge_gate_projection is not None
            assert self.edge_gate_bias is not None
            _, class_codes, _ = self._class_parameters()
            edge_codes = F.normalize(self.edge_gate_projection(class_codes), dim=-1)
            edge_logits = edge_codes @ edge_codes.t()
            edge_logits = edge_logits / math.sqrt(float(self.pair_dim)) + self.edge_gate_bias
        else:
            assert self.edge_gate_logits is not None
            edge_logits = 0.5 * (self.edge_gate_logits + self.edge_gate_logits.t())
        edge_gate = torch.sigmoid(edge_logits) * self.candidate_mask.to(edge_logits.dtype)
        interactions = torch.tanh(interactions) * edge_gate.unsqueeze(0)
        interactions = 0.5 * (interactions + interactions.transpose(1, 2))
        return interactions

    def forward(
        self,
        tokens: torch.Tensor,
        timesteps: torch.Tensor,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        class_features, attention = self.encode_classes(tokens, timesteps, return_attention=return_attention)
        _, unary_weight, _ = self._class_parameters()
        unary = torch.einsum("bcr,cr->bc", class_features, unary_weight)
        if self.semantic_conditioned:
            assert self.unary_bias_head is not None
            unary_bias = self.unary_bias_head(unary_weight).squeeze(-1)
        else:
            assert self.unary_bias is not None
            unary_bias = self.unary_bias
        unary = unary / math.sqrt(float(self.rank)) + unary_bias.unsqueeze(0)
        pairwise = self._pairwise_logits(class_features)
        logits, probabilities = mean_field_inference(
            unary,
            pairwise,
            iterations=self.mean_field_iterations,
        )
        return {
            "logits": logits,
            "probabilities": probabilities,
            "unary": unary,
            "pairwise": pairwise,
            "class_features": class_features,
            "attention": attention,
        }

    def fuse_with_visual(
        self,
        visual_logits: torch.Tensor,
        diffusion_unary: torch.Tensor,
        diffusion_pairwise: torch.Tensor | None,
        diffusion_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight = float(diffusion_weight)
        if not 0.0 <= weight <= 1.0:
            raise ValueError("diffusion_weight must be in [0, 1]")
        unary = (1.0 - weight) * visual_logits.float() + weight * diffusion_unary.float()
        pairwise = None if diffusion_pairwise is None else weight * diffusion_pairwise.float()
        return mean_field_inference(unary, pairwise, iterations=self.mean_field_iterations)

    def sparsity_loss(self) -> torch.Tensor:
        if not self.pairwise_enabled or not bool(self.candidate_mask.any()):
            return self.pair_kernel.new_tensor(0.0)
        if self.semantic_conditioned:
            assert self.edge_gate_projection is not None
            assert self.edge_gate_bias is not None
            _, class_codes, _ = self._class_parameters()
            edge_codes = F.normalize(self.edge_gate_projection(class_codes), dim=-1)
            edge_logits = edge_codes @ edge_codes.t()
            edge_logits = edge_logits / math.sqrt(float(self.pair_dim)) + self.edge_gate_bias
        else:
            assert self.edge_gate_logits is not None
            edge_logits = 0.5 * (self.edge_gate_logits + self.edge_gate_logits.t())
        gates = torch.sigmoid(edge_logits)
        return gates[self.candidate_mask].mean()
