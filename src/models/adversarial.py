from __future__ import annotations

import torch
from torch import nn
from torch.autograd import Function
from torch.nn import functional as F


class GradientReverseFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambd: float = 1.0) -> None:
        super().__init__()
        self.lambd = float(lambd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return grad_reverse(x, self.lambd)


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradientReverseFn.apply(x, float(lambd))


class DependencyAdversary(nn.Module):
    """Predict dependency-neighbor labels from residual features through GRL."""

    def __init__(
        self,
        num_classes: int = 20,
        feature_dim: int = 256,
        hidden_dim: int = 128,
        topk: int = 2,
        lambda_adv: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.topk = int(topk)
        self.grl = GradientReversalLayer(lambda_adv)
        self.class_emb = nn.Embedding(num_classes, hidden_dim)
        self.neighbor_emb = nn.Embedding(num_classes, hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(feature_dim + 2 * hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def dependency_pairs(self, dependency: torch.Tensor, topk: int | None = None) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        k = max(0, int(self.topk if topk is None else topk))
        if k == 0:
            return pairs
        for cls in range(self.num_classes):
            scores = dependency[:, cls].clone()
            scores[cls] = -float("inf")
            neighbors = torch.topk(scores, k=min(k, self.num_classes - 1)).indices.tolist()
            for neighbor in neighbors:
                if torch.isfinite(scores[neighbor]):
                    pairs.append((cls, int(neighbor)))
        return pairs

    def forward(
        self,
        z_res: torch.Tensor,
        labels: torch.Tensor,
        dependency: torch.Tensor,
        topk: int | None = None,
        grl_lambda: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = self.dependency_pairs(dependency, topk=topk)
        if not pairs:
            empty = z_res.new_zeros((0,))
            return empty, empty
        logits = []
        targets = []
        z_grl = grad_reverse(z_res, self.grl.lambd if grl_lambda is None else float(grl_lambda))
        batch = z_res.shape[0]
        device = z_res.device
        for cls, neighbor in pairs:
            cls_ids = torch.full((batch,), cls, device=device, dtype=torch.long)
            neighbor_ids = torch.full((batch,), neighbor, device=device, dtype=torch.long)
            feat = torch.cat(
                [z_grl[:, cls, :], self.class_emb(cls_ids), self.neighbor_emb(neighbor_ids)],
                dim=-1,
            )
            logits.append(self.net(feat).squeeze(-1))
            targets.append(labels[:, neighbor].float())
        return torch.cat(logits, dim=0), torch.cat(targets, dim=0)


def adversarial_loss(
    adversary: DependencyAdversary,
    z_res_clean: torch.Tensor,
    labels: torch.Tensor,
    dependency: torch.Tensor,
    topk: int = 2,
    grl_lambda: float = 1.0,
) -> torch.Tensor:
    logits, targets = adversary(z_res_clean, labels, dependency, topk=topk, grl_lambda=grl_lambda)
    if logits.numel() == 0:
        return z_res_clean.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits, targets)
