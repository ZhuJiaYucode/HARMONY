from __future__ import annotations

import torch


def compute_dependency_matrix(
    labels: torch.Tensor,
    method: str = "conditional_lift",
    clamp_negative: bool = True,
    normalize: str | bool | None = "none",
    eps: float = 1e-8,
) -> torch.Tensor:
    labels = labels.float()
    if labels.ndim != 2:
        raise ValueError(f"labels must be [N, C], got {tuple(labels.shape)}")
    n = max(int(labels.shape[0]), 1)
    p = labels.mean(dim=0)
    joint = labels.T @ labels / float(n)

    if method == "conditional_lift":
        cond = joint / p.clamp_min(eps).view(-1, 1)
        matrix = cond - p.view(1, -1)
    elif method == "pmi":
        denom = p.view(-1, 1) * p.view(1, -1)
        matrix = torch.log((joint + eps) / (denom + eps))
    elif method == "joint":
        matrix = joint
    else:
        raise ValueError(f"Unknown dependency method: {method}")

    matrix.fill_diagonal_(0.0)
    if clamp_negative:
        matrix = matrix.clamp_min(0.0)
    if normalize is True:
        normalize = "column"
    if normalize is False or normalize is None:
        normalize = "none"
    normalize = str(normalize).lower()
    if normalize == "row":
        matrix = matrix / matrix.sum(dim=1, keepdim=True).clamp_min(eps)
        matrix.fill_diagonal_(0.0)
    elif normalize == "column":
        matrix = matrix / matrix.sum(dim=0, keepdim=True).clamp_min(eps)
        matrix.fill_diagonal_(0.0)
    elif normalize != "none":
        raise ValueError(f"Unknown dependency normalization: {normalize}")
    return matrix


def topk_neighbors(matrix: torch.Tensor, k: int = 2) -> list[list[int]]:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    if k <= 0:
        return [[] for _ in range(matrix.shape[0])]
    neighbors: list[list[int]] = []
    for cls in range(matrix.shape[1]):
        scores = matrix[:, cls].clone()
        scores[cls] = -float("inf")
        keep = torch.topk(scores, k=min(k, matrix.shape[0] - 1)).indices.tolist()
        neighbors.append([int(i) for i in keep if torch.isfinite(scores[i]) and scores[i] > 0])
    return neighbors
