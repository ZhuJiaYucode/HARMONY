from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def compute_prototypes(features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError(f"features must be [N, C, D], got {tuple(features.shape)}")
    labels = labels.bool()
    num_classes = features.shape[1]
    global_mean = features.mean(dim=(0, 1))
    prototypes = []
    for cls in range(num_classes):
        mask = labels[:, cls]
        if mask.any():
            prototypes.append(features[mask, cls].mean(dim=0))
        else:
            prototypes.append(global_mean)
    return torch.stack(prototypes, dim=0)


class FeatureDecomposer(nn.Module):
    def __init__(
        self,
        num_classes: int = 20,
        feature_dim: int = 256,
        topk: int = 2,
        normalize_proto: bool = True,
        projection_method: str = "qr",
        ridge_eps: float = 1e-4,
        remove_strength: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.feature_dim = int(feature_dim)
        self.topk = int(topk)
        self.normalize_proto = bool(normalize_proto)
        self.projection_method = projection_method
        self.ridge_eps = float(ridge_eps)
        self.remove_strength = float(remove_strength)
        self.register_buffer("prototypes", torch.zeros(num_classes, feature_dim))
        self.register_buffer("dependency", torch.zeros(num_classes, num_classes))

    def set_state(self, prototypes: torch.Tensor, dependency: torch.Tensor) -> None:
        if prototypes.shape != self.prototypes.shape:
            raise ValueError(f"prototype shape mismatch: {tuple(prototypes.shape)}")
        if dependency.shape != self.dependency.shape:
            raise ValueError(f"dependency shape mismatch: {tuple(dependency.shape)}")
        self.prototypes.copy_(prototypes.float())
        self.dependency.copy_(dependency.float())

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if z.ndim != 3:
            raise ValueError(f"z must be [B, C, D], got {tuple(z.shape)}")
        if (
            self.topk <= 0
            or self.remove_strength <= 0
            or self.dependency.abs().sum() == 0
            or self.prototypes.abs().sum() == 0
        ):
            return z, torch.zeros_like(z)

        prototypes = self.prototypes
        if self.normalize_proto:
            prototypes = F.normalize(prototypes, dim=-1)

        z_cooc = torch.zeros_like(z)
        for cls in range(self.num_classes):
            scores = self.dependency[:, cls].clone()
            scores[cls] = -float("inf")
            k = min(self.topk, self.num_classes - 1)
            neighbors = torch.topk(scores, k=k).indices
            neighbors = neighbors[scores[neighbors] > 0]
            if neighbors.numel() == 0:
                continue
            basis = prototypes[neighbors]
            if self.projection_method == "simple":
                coeff = z[:, cls, :] @ basis.t()
                z_cooc[:, cls, :] = coeff @ basis
            elif self.projection_method == "qr":
                q, _ = torch.linalg.qr(basis.t(), mode="reduced")
                z_cooc[:, cls, :] = (z[:, cls, :] @ q) @ q.t()
            elif self.projection_method == "ridge":
                gram = basis @ basis.t()
                eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
                inv = torch.linalg.solve(gram + self.ridge_eps * eye, basis)
                z_cooc[:, cls, :] = (z[:, cls, :] @ basis.t()) @ inv
            else:
                raise ValueError(f"Unknown projection_method: {self.projection_method}")
        z_cooc = self.remove_strength * z_cooc
        return z - z_cooc, z_cooc
