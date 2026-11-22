from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .voc import VOCMultiLabelDataset
from src.utils.nc_compat import find_nc_project, load_nc_voclt_indices, save_split_json


def make_long_tail_indices(
    labels: torch.Tensor,
    imbalance_factor: float = 20.0,
    seed: int = 42,
) -> list[int]:
    """Class-aware deterministic downsampling for multi-label VOC."""

    labels_np = labels.cpu().numpy().astype(bool)
    num_samples, num_classes = labels_np.shape
    counts = labels_np.sum(axis=0)
    order = np.argsort(-counts)
    max_count = max(int(counts.max()), 1)
    rng = np.random.default_rng(seed)
    keep = np.zeros(num_samples, dtype=bool)

    for rank, cls in enumerate(order):
        if counts[cls] == 0:
            continue
        exponent = rank / max(num_classes - 1, 1)
        target = int(round(max_count * (imbalance_factor ** -exponent)))
        target = max(1, min(target, int(counts[cls])))
        candidates = np.flatnonzero(labels_np[:, cls])
        rng.shuffle(candidates)
        keep[candidates[:target]] = True

    if not keep.any():
        keep[:] = True
    return np.flatnonzero(keep).tolist()


def fallback_class_split(labels: torch.Tensor) -> dict[str, list[int]]:
    counts = labels.float().sum(dim=0).cpu().numpy()
    order = np.argsort(-counts)
    group = max(1, len(order) // 3)
    return {
        "head": [int(i) for i in order[:group]],
        "medium": [int(i) for i in order[group : len(order) - group]],
        "tail": [int(i) for i in order[len(order) - group :]],
    }


class VOCLongTailDataset(VOCMultiLabelDataset):
    def __init__(
        self,
        *args,
        imbalance_factor: float = 20.0,
        seed: int = 42,
        split_index_path: str | Path | None = None,
        apply_to_split: bool = True,
        use_nc_voclt: bool = False,
        nc_project_path: str | Path | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.class_split: dict[str, list[int]] | None = None
        self.class_counts: list[int] | None = None
        self.split_source = "full"
        if not apply_to_split:
            return

        split_path = Path(split_index_path) if split_index_path else None
        if split_path and split_path.exists():
            with split_path.open("r", encoding="utf-8") as handle:
                saved = json.load(handle)
            indices = saved.get("train_indices", saved if isinstance(saved, list) else [])
            self.class_split = saved.get("class_split")
            self.class_counts = saved.get("class_counts")
            self.split_source = saved.get("source", "saved")
        else:
            nc_project = find_nc_project(nc_project_path) if use_nc_voclt else None
            nc_split = load_nc_voclt_indices(nc_project, self.image_ids) if nc_project else None
            if nc_split is not None and len(nc_split["train_indices"]) > 0:
                indices = [int(i) for i in nc_split["train_indices"]]
                self.image_ids = list(nc_split["image_ids"])
                self.labels = torch.as_tensor(nc_split["labels"], dtype=torch.float32)
                self.class_split = nc_split.get("class_split")
                self.class_counts = nc_split.get("class_counts")
                self.split_source = "nc_project"
                if split_path:
                    save_split_json(
                        {
                            "train_indices": indices,
                            "image_ids": self.image_ids,
                            "class_counts": self.class_counts,
                            "class_split": self.class_split,
                            "class_order": nc_split.get("class_order"),
                            "imbalance_factor": imbalance_factor,
                            "seed": seed,
                            "source": "nc_project",
                            "nc_project_path": str(nc_project),
                        },
                        split_path,
                )
                return

            if use_nc_voclt:
                if nc_project is None:
                    print("warning: NC project not found; using fallback VOC-LT construction")
                else:
                    print(f"warning: NC VOC-LT split files not found in {nc_project}; using fallback VOC-LT construction")
            indices = make_long_tail_indices(self.labels, imbalance_factor=imbalance_factor, seed=seed)
            labels_subset = self.labels[indices]
            self.class_split = fallback_class_split(labels_subset)
            self.class_counts = [int(x) for x in labels_subset.sum(dim=0).tolist()]
            self.split_source = "fallback"
            if split_path:
                save_split_json(
                    {
                        "train_indices": indices,
                        "class_counts": self.class_counts,
                        "class_split": self.class_split,
                        "class_order": list(range(self.labels.shape[1])),
                        "imbalance_factor": imbalance_factor,
                        "seed": seed,
                        "source": "fallback",
                    },
                    split_path,
                )

        self.image_ids = [self.image_ids[i] for i in indices]
        self.labels = self.labels[indices]
        if self.class_split is None:
            self.class_split = fallback_class_split(self.labels)
        if self.class_counts is None:
            self.class_counts = [int(x) for x in self.labels.sum(dim=0).tolist()]
