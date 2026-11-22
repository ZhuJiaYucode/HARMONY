from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


def _sha256_text(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _sha256_tensor(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def deterministic_partition_indices(
    samples: int,
    *,
    fit_fraction: float,
    split_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if samples < 2:
        raise ValueError("fit/calibration partition requires at least two samples")
    if not 0.0 < float(fit_fraction) < 1.0:
        raise ValueError("fit_fraction must be in (0, 1)")
    split_rng = np.random.default_rng(int(split_seed))
    permutation = split_rng.permutation(samples)
    fit_size = int(round(float(fit_fraction) * samples))
    fit_size = min(max(fit_size, 1), samples - 1)
    return np.sort(permutation[:fit_size]), np.sort(permutation[fit_size:])


class PositiveLabelBudgetDataset(Dataset):
    """Expose a deterministic subset of positives while preserving known negatives."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        visible_positive_fraction: float,
        mask_seed: int,
        fit_fraction: float,
        split_seed: int,
        partition: str,
        unknown_value: float = -1.0,
    ) -> None:
        fraction = float(visible_positive_fraction)
        if not 0.0 < fraction <= 1.0:
            raise ValueError("visible_positive_fraction must be in (0, 1]")
        if not 0.0 < float(fit_fraction) < 1.0:
            raise ValueError("fit_fraction must be in (0, 1)")
        partition = str(partition).lower()
        if partition not in {"fit", "calibration", "all"}:
            raise ValueError("partition must be fit, calibration, or all")

        labels = torch.as_tensor(getattr(dataset, "labels"), dtype=torch.float32)
        if labels.ndim != 2:
            raise ValueError("label-budget datasets require labels with shape [N,C]")
        if not torch.all((labels == 0) | (labels == 1)):
            raise ValueError("source labels must be binary before applying a budget")
        image_ids = [str(value) for value in getattr(dataset, "image_ids")]
        if len(image_ids) != len(labels):
            raise ValueError("image id and label counts differ")

        mask_rng = np.random.default_rng(int(mask_seed))
        draws = torch.from_numpy(mask_rng.random(labels.shape))
        positive = labels > 0
        visible_positive = positive & (draws < fraction)
        observed = labels.clone()
        observed[positive & ~visible_positive] = float(unknown_value)

        fit_indices, calibration_indices = deterministic_partition_indices(
            len(labels), fit_fraction=fit_fraction, split_seed=split_seed
        )
        if partition == "fit":
            indices = fit_indices
        elif partition == "calibration":
            indices = calibration_indices
        else:
            indices = np.arange(len(labels), dtype=np.int64)

        self.dataset = dataset
        self.indices = [int(value) for value in indices.tolist()]
        self.labels = observed[self.indices]
        self.full_labels = labels[self.indices]
        self.known_mask = self.labels >= 0
        self.image_ids = [image_ids[index] for index in self.indices]
        self.class_split = getattr(dataset, "class_split", None)
        self.class_counts = [
            int(value) for value in (self.labels > 0).sum(dim=0).tolist()
        ]
        self.split_source = getattr(dataset, "split_source", None)
        self.classes = getattr(dataset, "classes", None)
        self.num_classes = int(labels.shape[1])

        full_positive = positive.sum(dim=0)
        visible_all = visible_positive.sum(dim=0)
        selected_positive = (self.full_labels > 0).sum(dim=0)
        selected_visible = (self.labels > 0).sum(dim=0)
        self.label_budget_manifest: dict[str, Any] = {
            "protocol": "nested_positive_visibility_v1",
            "visible_positive_fraction": fraction,
            "mask_seed": int(mask_seed),
            "fit_fraction": float(fit_fraction),
            "split_seed": int(split_seed),
            "partition": partition,
            "unknown_value": float(unknown_value),
            "unknown_semantics": "hidden positive; excluded from every supervised loss",
            "known_negative_semantics": "original negatives remain observed",
            "source_samples": int(len(labels)),
            "selected_samples": int(len(self.indices)),
            "fit_samples": int(len(fit_indices)),
            "calibration_samples": int(len(calibration_indices)),
            "source_positive_total": int(positive.sum()),
            "visible_positive_total_all_images": int(visible_positive.sum()),
            "selected_positive_total": int((self.full_labels > 0).sum()),
            "selected_visible_positive_total": int((self.labels > 0).sum()),
            "source_positive_per_class": [int(value) for value in full_positive.tolist()],
            "visible_positive_per_class_all_images": [
                int(value) for value in visible_all.tolist()
            ],
            "selected_positive_per_class": [
                int(value) for value in selected_positive.tolist()
            ],
            "selected_visible_positive_per_class": [
                int(value) for value in selected_visible.tolist()
            ],
            "zero_visible_positive_classes": [
                int(index)
                for index, value in enumerate(selected_visible.tolist())
                if int(value) == 0
            ],
            "source_image_ids_sha256": _sha256_text(image_ids),
            "selected_image_ids_sha256": _sha256_text(self.image_ids),
            "fit_image_ids_sha256": _sha256_text(
                [image_ids[int(index)] for index in fit_indices]
            ),
            "calibration_image_ids_sha256": _sha256_text(
                [image_ids[int(index)] for index in calibration_indices]
            ),
            "visible_positive_mask_sha256": _sha256_tensor(visible_positive),
            "observed_labels_sha256": _sha256_tensor(observed),
        }

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        source_index = self.indices[index]
        image, _label, image_id = self.dataset[source_index]
        return image, self.labels[index].clone(), image_id
