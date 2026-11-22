from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticMultiLabelDataset(Dataset):
    """Small deterministic multi-label dataset for CI and smoke runs."""

    def __init__(
        self,
        num_samples: int = 128,
        num_classes: int = 20,
        image_size: int = 64,
        seed: int = 42,
        imbalance: bool = True,
        cooccurrence: bool = True,
    ) -> None:
        self.num_samples = int(num_samples)
        self.num_classes = int(num_classes)
        self.image_size = int(image_size)
        self.seed = int(seed)
        rng = np.random.default_rng(seed)

        if imbalance:
            probs = np.linspace(0.45, 0.06, num_classes)
        else:
            probs = np.full(num_classes, 0.25)

        labels = rng.random((num_samples, num_classes)) < probs[None, :]
        if cooccurrence and num_classes >= 4:
            for j in range(0, min(num_classes - 1, 8), 2):
                mask = labels[:, j] & (rng.random(num_samples) < 0.7)
                labels[mask, j + 1] = True
        empty = ~labels.any(axis=1)
        labels[empty, rng.integers(0, num_classes, size=int(empty.sum()))] = True
        self.labels = torch.from_numpy(labels.astype(np.float32))
        self.class_counts = [int(value) for value in self.labels.sum(dim=0).tolist()]
        self.images = self._render_images(rng)
        self.image_ids = [f"synthetic_{i:05d}" for i in range(num_samples)]

    def _render_images(self, rng: np.random.Generator) -> torch.Tensor:
        size = self.image_size
        images = rng.normal(loc=0.04, scale=0.03, size=(self.num_samples, 3, size, size)).astype(np.float32)
        images = np.clip(images, 0.0, 1.0)
        patch = max(4, size // 8)

        for sample_idx in range(self.num_samples):
            positives = np.flatnonzero(self.labels[sample_idx].numpy() > 0)
            for cls in positives:
                angle = 2.0 * math.pi * (cls / max(self.num_classes, 1))
                cx = int((0.5 + 0.35 * math.cos(angle)) * (size - patch))
                cy = int((0.5 + 0.35 * math.sin(angle)) * (size - patch))
                color = np.array(
                    [
                        ((cls * 37) % 255) / 255.0,
                        ((cls * 67 + 50) % 255) / 255.0,
                        ((cls * 97 + 90) % 255) / 255.0,
                    ],
                    dtype=np.float32,
                )
                images[sample_idx, :, cy : cy + patch, cx : cx + patch] += color[:, None, None] * 0.8
        return torch.from_numpy(np.clip(images, 0.0, 1.0))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        return self.images[index].clone(), self.labels[index].clone(), self.image_ids[index]
