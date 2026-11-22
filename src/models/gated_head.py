from __future__ import annotations

import torch
from torch import nn


class GatedClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 20,
        feature_dim: int = 256,
        gate_eps: float = 0.2,
        gate_k: float = 5.0,
        learnable_tau: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.feature_dim = int(feature_dim)
        self.gate_eps = float(gate_eps)
        self.gate_k = float(gate_k)
        self.w_vis = nn.Parameter(torch.randn(num_classes, feature_dim) * 0.02)
        self.w_ctx = nn.Parameter(torch.randn(num_classes, feature_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_classes))
        tau = torch.zeros(num_classes)
        if learnable_tau:
            self.tau = nn.Parameter(tau)
        else:
            self.register_buffer("tau", tau)

    def forward(self, z_res: torch.Tensor, z_cooc: torch.Tensor) -> dict[str, torch.Tensor]:
        s_vis = (z_res * self.w_vis.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)
        s_ctx = (z_cooc * self.w_ctx.unsqueeze(0)).sum(dim=-1)
        gate = self.gate_eps * torch.sigmoid(self.gate_k * (s_vis - self.tau.unsqueeze(0)))
        logits = s_vis + gate * s_ctx
        return {"logits": logits, "vis_logits": s_vis, "ctx_logits": s_ctx, "gate": gate}
